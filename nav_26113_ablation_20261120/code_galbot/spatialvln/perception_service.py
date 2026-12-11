"""Loopback-only model service shared by isolated Habitat worker processes."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import requests


class PerceptionError(RuntimeError):
    """A local model failure, containing only HTTP status and exception class."""
    def __init__(self, message, error_code=None, http_status=None, model_error_type=None):
        super().__init__(message)
        self.error_code = error_code if isinstance(error_code, str) and error_code.isidentifier() else None
        self.http_status = http_status if type(http_status) is int and 100 <= http_status <= 599 else None
        self.model_error_type = (model_error_type if isinstance(model_error_type, str)
                                 and model_error_type.isidentifier() and len(model_error_type) < 80 else None)


def implementation_sha256():
    """Match runner's hash of the local spatialvln Python implementation."""
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


class ObservationJob:
    def __init__(self, semantics, complete, cancel_event=None):
        self.semantics, self.complete = semantics, complete
        self.cancel_event = cancel_event or threading.Event()

    def cancel(self):
        """Cancel this client's unfinished stream, leaving completed results intact."""
        if self.complete.done():
            return False
        self.cancel_event.set()
        _fail_pending(self.semantics, PerceptionError("Local staged observation cancelled", error_code="cancelled"))
        # Future.cancel() cannot interrupt an already running HTTP reader. The
        # reader observes this flag on the next heartbeat and closes its own
        # response. Queued readers check it before making an HTTP request.
        return True


def _fail_pending(future, error):
    try:
        future.set_exception(error)
    except InvalidStateError:
        pass  # A semantic reply or cancellation won the race.


def encode_observation(rgb, depth):
    buf = io.BytesIO()
    np.savez(buf, rgb=rgb, depth=depth)
    return buf.getvalue()


class RemotePerception:
    def __init__(self, port=18765):
        self.url = "http://127.0.0.1:%d" % port
        self.session = requests.Session()
        # Local model RPC must never inherit HTTP(S)/ALL_PROXY from the shell.
        self.session.trust_env = False
        try:
            # Non-streamed get consumes the response body before returning.
            response = self.session.get(self.url+"/health", timeout=10)
            response.raise_for_status()
            self.backend = response.json()
        except Exception:
            self.session.close()
            raise
        self._pool = None
        self._state_lock = threading.Lock()
        self._jobs = set()
        self._closed = False

    def observe(self, rgb, depth):
        try:
            response = self.session.post(self.url+"/observe", data=encode_observation(rgb, depth), timeout=600)
        except requests.RequestException:
            raise PerceptionError("Local perception transport failure", error_code="transport_error") from None
        if not response.ok:
            kind = "unknown"
            try:
                reported = response.json().get("error", "unknown")
                if isinstance(reported,str) and reported.isidentifier() and len(reported)<80:
                    kind = reported
            except (ValueError,AttributeError):
                pass
            raise PerceptionError("Local perception HTTP %d (%s)" % (response.status_code,kind),
                                  error_code="http_error", http_status=response.status_code,
                                  model_error_type=kind if kind != "unknown" else None)
        try:
            return response.json()
        except ValueError:
            raise PerceptionError("Local perception response is not JSON", error_code="invalid_response_json",
                                  http_status=response.status_code) from None

    def start_observation(self, rgb, depth):
        if not self.backend.get("stream_semantics", False):
            raise PerceptionError("Perception service does not support staged observations")
        # Simulator arrays are copied before another owner could mutate them.
        rgb_copy, depth_copy = np.array(rgb, copy=True), np.array(depth, copy=True)
        with self._state_lock:
            if self._closed:
                raise PerceptionError("Perception client is closed")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1)
            semantics, cancel_event = Future(), threading.Event()
            complete = self._pool.submit(self._stream, rgb_copy, depth_copy, semantics, cancel_event)
            job = ObservationJob(semantics, complete, cancel_event)
            self._jobs.add(job)
        # Register outside the lock: an already-complete future invokes this
        # callback synchronously, which otherwise deadlocks on _state_lock.
        complete.add_done_callback(lambda unused: self._forget_job(job))
        return job

    def _forget_job(self, job):
        with self._state_lock:
            self._jobs.discard(job)

    def _stream(self, rgb, depth, semantics, cancel_event):
        try:
            if cancel_event.is_set():
                raise PerceptionError("Local staged observation cancelled", error_code="cancelled")
            with self.session.post(self.url+"/observe-stream", data=encode_observation(rgb, depth),
                                   timeout=600, stream=True) as response:
                if response.status_code != 200:
                    raise PerceptionError("Local streamed perception HTTP %d" % response.status_code,
                                          error_code="http_error", http_status=response.status_code)
                complete = None
                # chunk_size=1 makes the first flushed line visible immediately,
                # even when it is smaller than urllib3's default read buffer.
                for line in response.iter_lines(chunk_size=1):
                    if cancel_event.is_set():
                        raise PerceptionError("Local staged observation cancelled", error_code="cancelled")
                    if not line:
                        continue
                    message = json.loads(line)
                    kind = message.get("kind")
                    if kind == "heartbeat":
                        continue
                    if kind == "semantics" and not semantics.done() and complete is None:
                        try:
                            semantics.set_result(message["evidence"])
                        except InvalidStateError:
                            raise PerceptionError("Local staged observation cancelled", error_code="cancelled") from None
                    elif kind == "complete" and semantics.done() and complete is None:
                        complete = message["evidence"]
                    elif kind == "error":
                        details = message.get("evidence")
                        reported = details.get("error") if isinstance(details, dict) else None
                        raise PerceptionError("Local streamed perception model failure", error_code="model_error",
                                              http_status=200, model_error_type=reported)
                    else:
                        raise PerceptionError("Invalid staged observation message order", error_code="invalid_message_order")
                if not semantics.done() or complete is None:
                    raise PerceptionError("Incomplete staged observation stream", error_code="incomplete_stream")
                if cancel_event.is_set():
                    raise PerceptionError("Local staged observation cancelled", error_code="cancelled")
                return complete
        except Exception as error:
            # Do not leak transport response bodies through future exceptions.
            safe = error if isinstance(error, PerceptionError) else PerceptionError(
                "Local staged observation transport or schema failure", error_code="transport_or_schema_error")
            _fail_pending(semantics, safe)
            raise safe from None

    def close(self):
        with self._state_lock:
            self._closed = True
            jobs, pool = list(self._jobs), self._pool
        for job in jobs:
            job.cancel()
        if pool is not None:
            pool.shutdown(wait=True)
        self.session.close()


def make_handler(model, lock, metadata):
    """Factory also permits real loopback streaming tests without GPU models."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "Unknown endpoint"})
            self.reply(200, dict(metadata, stream_semantics=True))

        def do_POST(self):
            streaming = self.path == "/observe-stream"
            if self.path not in ("/observe", "/observe-stream"):
                return self.reply(404, {"error": "Unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self.reply(400, {"error": "Invalid payload length"})
            if not 0 < length <= 24*1024*1024:
                return self.reply(413, {"error": "Invalid payload length"})
            stream_started = False
            write_lock = threading.Lock()
            heartbeat_stop = threading.Event()
            disconnected = threading.Event()
            heartbeat_thread = None

            def emit(kind, evidence=None):
                message = {"kind": kind}
                if kind != "heartbeat":
                    message["evidence"] = evidence
                payload = json.dumps(message, allow_nan=False).encode()+b"\n"
                with write_lock:
                    if disconnected.is_set():
                        raise BrokenPipeError("Observation consumer disconnected")
                    self.wfile.write(payload)
                    self.wfile.flush()

            def heartbeat():
                while not heartbeat_stop.wait(.5):
                    try:
                        emit("heartbeat")
                    except OSError:
                        disconnected.set()
                        heartbeat_stop.set()
                        return

            try:
                with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as archive:
                    rgb, depth = archive["rgb"], archive["depth"]
                start = time.monotonic()
                if streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    stream_started = True
                    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True,
                        name="spatialvln-observation-heartbeat")
                    heartbeat_thread.start()
                with lock:
                    queued = time.monotonic()-start
                    if streaming:
                        if disconnected.is_set():
                            raise BrokenPipeError("Observation consumer disconnected")
                        result = model.observe(rgb, depth,
                            semantics_callback=lambda evidence: emit("semantics", evidence))
                    else:
                        result = model.observe(rgb, depth)
                result["service_queue_seconds"] = queued
                result["service_total_seconds"] = time.monotonic()-start
                if streaming:
                    emit("complete", result)
                else:
                    self.reply(200, result)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                import traceback
                traceback.print_exc()
                if stream_started:
                    try:
                        emit("error", {"error": type(error).__name__})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.reply(500, {"error": type(error).__name__})
            finally:
                heartbeat_stop.set()
                if heartbeat_thread is not None:
                    heartbeat_thread.join(timeout=2.)
    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--region-device", help="Optional distinct CUDA device for parallel SpatialBot region captions")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--model-root", default="/raid/data/lu_ckpt/spatialvln/models")
    p.add_argument("--cache-path", help="Observation cache file; defaults to the shared perception cache")
    args = p.parse_args()
    import torch
    torch.set_num_threads(2)
    from spatialvln.perception import ASSET_ROOT, SpatialPerception
    cache_path = Path(args.cache_path or ASSET_ROOT / "cache/perception.sqlite").expanduser().resolve()
    cache_existed_at_startup = cache_path.exists()
    model = SpatialPerception(device=args.device, model_root=args.model_root,
                              batch_size=args.batch_size, cache_path=cache_path,
                              region_device=args.region_device)
    lock = threading.Lock()

    Handler = make_handler(model, lock, {
        "backend": getattr(model, "backend", "SpatialBot+RAM+GroundingDINO"),
        "source_sha256": implementation_sha256(),
        "max_new_tokens": model.descriptor.max_new_tokens,
        "pid": os.getpid(), "device": args.device, "batch_size": args.batch_size,
        "cache_path": str(cache_path), "cache_existed_at_startup": cache_existed_at_startup})

    print(json.dumps({"status": "ready", "port": args.port, "device": args.device,
                      "cache_path":str(cache_path),
                      "cache_existed_at_startup":cache_existed_at_startup}), flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    try:
        server.serve_forever()
    finally:
        try:
            server.server_close()
        finally:
            model.close()


if __name__ == "__main__":
    main()
