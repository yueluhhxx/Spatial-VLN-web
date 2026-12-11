"""Small, bounded OpenAI-compatible Responses client.

The historical default remains Ark.  A compatible gateway can be selected at
runtime with ``SPATIALVLN_API_URL`` and a credential supplied through
``SPATIALVLN_API_KEY`` or ``GALBOT_API_KEY``.  Credentials never enter run
metadata or request audit files.
"""
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


class APIError(RuntimeError):
    pass


def _quote_bare_object_keys(text):
    """Quote JavaScript-style identifier keys without touching string data.

    Some OpenAI-compatible models occasionally return an otherwise valid JSON
    object such as ``{action:"front",confidence:0.9}``.  Keep this repair
    deliberately narrow: only an identifier immediately following ``{`` or
    ``,`` and immediately preceding ``:`` is changed.  Values, quotes,
    comments, trailing commas and other non-JSON syntax remain invalid.
    """
    output, index, in_string, escaped = [], 0, False, False
    while index < len(text):
        character = text[index]
        if in_string:
            output.append(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            index += 1
            continue
        if character == '"':
            in_string = True
            output.append(character)
            index += 1
            continue
        output.append(character)
        index += 1
        if character not in "{,":
            continue
        while index < len(text) and text[index].isspace():
            output.append(text[index])
            index += 1
        match = re.match(r"[A-Za-z_][A-Za-z0-9_]*", text[index:])
        if match is None:
            continue
        key = match.group(0)
        end = index + len(key)
        colon = end
        while colon < len(text) and text[colon].isspace():
            colon += 1
        if colon < len(text) and text[colon] == ":":
            output.extend(('"', key, '"'))
            index = end
    return "".join(output)


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    errors = []
    for candidate in (text, _quote_bare_object_keys(text)):
        try:
            return json.loads(candidate)
        except ValueError as error:
            errors.append(error)
        start = candidate.find("{")
        if start >= 0:
            try:
                return json.JSONDecoder().raw_decode(candidate[start:])[0]
            except ValueError as error:
                errors.append(error)
    raise errors[-1]


def token_usage(result):
    """Retain numeric usage only, including usage on provider error responses."""
    value = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(value, dict):
        return {}
    usage = {}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        if type(value.get(key)) is int and value[key] >= 0:
            usage[key] = value[key]
    for key, fields in (("input_tokens_details", ("cached_tokens",)),
                        ("output_tokens_details", ("reasoning_tokens",))):
        details = value.get(key)
        if isinstance(details, dict):
            selected = {field: details[field] for field in fields
                        if type(details.get(field)) is int and details[field] >= 0}
            if selected:
                usage[key] = selected
    return usage


def complete_usage(usage):
    return all(type(usage.get(key)) is int and usage[key] >= 0
               for key in ("input_tokens", "output_tokens", "total_tokens"))


class ArkClient:
    def __init__(self, model="deepseek-v4-1-flash-260910", key_file=None,
                 concurrency=4, timeout=90, retries=3, audit_path=None, trust_env=True):
        self.model = model
        self._key = (os.environ.get("SPATIALVLN_API_KEY", "") or
                     os.environ.get("GALBOT_API_KEY", "") or
                     os.environ.get("ARK_API_KEY", ""))
        if not self._key and key_file:
            self._key = Path(key_file).read_text().strip()
        if not self._key:
            raise APIError("Set SPATIALVLN_API_KEY, GALBOT_API_KEY, ARK_API_KEY, "
                           "or --key-file (outside the repository).")
        self.url = os.environ.get(
            "SPATIALVLN_API_URL",
            "https://ark.cn-beijing.volces.com/api/v3/responses")
        if not re.fullmatch(r"https://[^\s]+", self.url):
            raise APIError("SPATIALVLN_API_URL must be an HTTPS URL.")
        self._local = threading.local()
        self._limit = threading.BoundedSemaphore(concurrency)
        self._lock = threading.Lock()
        self.trust_env = trust_env
        self._sessions = []
        self.timeout, self.retries = timeout, retries
        self.calls = []
        self.audit_path = Path(audit_path) if audit_path else None
        self.calls_path = self.audit_path.with_name("api_calls.jsonl") if self.audit_path else None
        self.attempts_path = self.audit_path.with_name("api_attempts.jsonl") if self.audit_path else None
        self.responses_path = self.audit_path.with_name("api_responses.jsonl") if self.audit_path else None
        self._next_call_id = 0
        self._step_index = None

    def set_context(self, step_index=None):
        """Attach rollout bookkeeping to subsequent requests, never to prompts.

        The runner changes this only after the preceding step's workers join.
        Each concurrent request captures its own immutable context at entry.
        """
        if step_index is not None and (type(step_index) is not int or step_index < 0):
            raise ValueError("step_index must be a nonnegative integer or None")
        with self._lock:
            self._step_index = step_index

    @staticmethod
    def _append(path, record):
        if path is not None:
            with path.open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def json(self, system, data, stage="reasoning", max_tokens=1200):
        # No search tools: navigation decisions use only the supplied evidence.
        payload = {"model": self.model, "stream": False, "store": False,
                   "thinking": {"type": "disabled"}, "temperature": 0,
                   "max_output_tokens": max_tokens,
                   "input": [{"role": "system", "content": system +
                              " Return only a valid JSON object, no markdown."},
                             {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]}
        start = time.monotonic()
        with self._lock:
            self._next_call_id += 1
            identity = {"call_id": self._next_call_id, "stage": stage,
                        "model": self.model, "step_index": self._step_index}
            # Audit only model inputs, never HTTP headers or credentials.
            self._append(self.audit_path, dict(identity, payload=payload))
        call = dict(identity, status="error", attempts=0, attempt_records=[], usage={},
                    usage_scope="all_attempts_in_attempt_records",
                    started_utc=datetime.now(timezone.utc).isoformat(),
                    started_monotonic=start)
        error = "request failed"
        try:
            with self._limit:
                call["semaphore_wait_seconds"] = time.monotonic()-start
                if not hasattr(self._local, "session"):
                    self._local.session = requests.Session()
                    self._local.session.trust_env = self.trust_env
                    with self._lock:
                        self._sessions.append(self._local.session)
                for attempt in range(self.retries):
                    attempt_start = time.monotonic()
                    record = dict(identity, attempt=attempt+1, status="transport_error",
                                  http_status=None, usage={}, usage_reported=False,
                                  started_monotonic=attempt_start)
                    try:
                        response = self._local.session.post(
                            self.url,
                            headers={"Authorization": "Bearer " + self._key},
                            json=payload, timeout=(15, self.timeout))
                        record["http_status"] = response.status_code
                        if response.status_code != 200:
                            record["status"] = "http_error"
                            # Only numeric usage may be retained from an error
                            # response; never persist its body, message or headers.
                            try:
                                record["usage"] = token_usage(response.json())
                                record["usage_reported"] = bool(record["usage"])
                            except (ValueError, requests.RequestException):
                                pass
                            error = "Ark HTTP %d" % response.status_code
                            if response.status_code not in (408, 429, 500, 502, 503, 504):
                                raise APIError(error)
                        else:
                            record["status"] = "invalid_response_json"
                            result = response.json()
                            if not isinstance(result, dict):
                                raise ValueError("expected response object")
                            record["usage"] = token_usage(result)
                            record["usage_reported"] = bool(record["usage"])
                            record["status"] = "invalid_output_json"
                            output = "".join(c.get("text", "") for o in result.get("output", [])
                                             if o.get("type") == "message"
                                             for c in o.get("content", []) if c.get("type") == "output_text")
                            with self._lock:
                                self._append(self.responses_path, dict(identity, attempt=attempt+1,
                                                                      output_text=output))
                            parsed = parse_json(output)
                            if not isinstance(parsed, dict):
                                record["status"] = "non_object_output"
                                raise ValueError("expected object")
                            record["status"] = "success"
                            call["status"] = "success"
                            # Legacy field is the final accepted attempt only.
                            # New accounting MUST use all physical attempts.
                            call["usage"] = record["usage"]
                            return parsed
                    except (requests.RequestException, ValueError):
                        error = "Ark connection, timeout, or invalid JSON response"
                    finally:
                        ended = time.monotonic()
                        record.update(seconds=ended-attempt_start, ended_monotonic=ended,
                                      usage_complete=complete_usage(record["usage"]))
                        call["attempt_records"].append(record)
                        call["attempts"] = len(call["attempt_records"])
                        # Persist each attempt before a retry or call return so
                        # a later interrupted call cannot erase known usage.
                        with self._lock:
                            self._append(self.attempts_path, record)
                    if attempt+1 < self.retries:
                        time.sleep(min(2**attempt, 4))
            raise APIError(error)
        finally:
            ended = time.monotonic()
            call.update(seconds=ended-start, ended_monotonic=ended,
                        usage_complete=bool(call["attempt_records"]) and all(
                            r["usage_complete"] for r in call["attempt_records"]))
            with self._lock:
                self.calls.append(call)
                self._append(self.calls_path, call)

    def close(self):
        """Close owned connections after the planner has joined its workers."""
        with self._lock:
            sessions, self._sessions = self._sessions, []
        for session in sessions:
            session.close()
