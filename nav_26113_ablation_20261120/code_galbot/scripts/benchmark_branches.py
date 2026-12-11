#!/usr/bin/env python3
"""Replay one val-seen development decision to measure W/R concurrency.

This is an API microbenchmark, not a navigation evaluation. No simulator, goal,
reference path, result metric, or fixed20 trace is read. One instruction
decomposition is frozen across every trial; memory/progress/history are reset
before each decision. The script performs no requests until explicitly run.

Example (after a development rollout has produced its trace):
  python scripts/benchmark_branches.py \
    --trace /raid/data/lu_ckpt/spatialvln/runs/dev/episodes/137/trace.json \
    --instruction-file /raid/data/lu_ckpt/spatialvln/dev_instruction.txt \
    --output /raid/data/lu_ckpt/spatialvln/benchmarks/branches.json
"""
import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spatialvln.api import ArkClient
from spatialvln.planner import Planner


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


class RecordingClient:
    """Record prompt hashes without exposing authorization/request headers."""
    def __init__(self, client):
        self.client = client
        self.requests = []
        self.lock = threading.Lock()

    def json(self, system, data, stage, max_tokens):
        with self.lock:
            self.requests.append({
                "stage": stage,
                "prompt_sha256": digest({"system": system, "data": data, "max_tokens": max_tokens}),
            })
        return self.client.json(system, data, stage, max_tokens)


def frozen_history(trace, step):
    history = []
    for row in trace[:step]:
        selected = row.get("executed_action")
        if not selected or selected == "stop" or "motion" not in row:
            continue
        candidate = next((c for c in row["candidates"] if c["id"] == selected), None)
        if candidate is not None:
            history.append({"action": copy.deepcopy(candidate), "motion": copy.deepcopy(row["motion"])})
    return history


def frozen_odometry(row, step):
    """Preserve measured state; never invent travel for an older noninitial row."""
    value = row.get("odometry")
    if value is None:
        if step != 0:
            raise ValueError("Noninitial trace row has no saved odometry; use a trace that records it")
        return {"navigation_distance_m": 0.0, "physical_distance_m": 0.0,
                "heading_from_start_degrees": 0.0}, "legacy_initial_zero"
    fields = ("navigation_distance_m", "physical_distance_m", "heading_from_start_degrees")
    if (not isinstance(value, dict) or any(
            not isinstance(value.get(field), (int, float)) or isinstance(value.get(field), bool)
            or not math.isfinite(value[field]) for field in fields)):
        raise ValueError("Saved odometry must contain finite measured distance and heading fields")
    return copy.deepcopy(value), "saved_trace_odometry"


def token_totals(calls):
    totals = {}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        values = [call.get("usage", {}).get(field) for call in calls]
        totals[field] = sum(values) if values and all(isinstance(v, (int, float)) for v in values) else None
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, required=True)
    instruction = parser.add_mutually_exclusive_group(required=True)
    instruction.add_argument("--instruction")
    instruction.add_argument("--instruction-file", type=Path)
    parser.add_argument("--step", type=int, default=0, help="Zero-based row in the development trace")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1, help="Paired serial/parallel warmup rounds")
    parser.add_argument("--model", default="deepseek-v4-1-flash-260910")
    parser.add_argument("--key-file", default="/raid/data/lu_ckpt/spatialvln/.ark_api_key")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup nonnegative")
    if args.output.exists():
        parser.error("output already exists; choose a new path to preserve previous measurements")
    trace_path = args.trace.resolve()
    config_path = trace_path.parents[2] / "config.json"
    source_config = json.loads(config_path.read_text())
    manifest = source_config.get("manifest", {})
    if manifest.get("split") != "val_seen":
        parser.error("Only independently selected val_seen development traces are accepted")
    if trace_path.parent.name not in [str(i) for i in manifest.get("episode_ids", [])]:
        parser.error("Trace episode is absent from its source development manifest")
    trace = json.loads(trace_path.read_text())
    if not 0 <= args.step < len(trace):
        parser.error("step is outside the saved trace")
    row = trace[args.step]
    odometry, odometry_source = frozen_odometry(row, args.step)
    text = args.instruction_file.read_text().strip() if args.instruction_file else args.instruction.strip()
    if not text:
        parser.error("instruction is empty")

    api = ArkClient(model=args.model, key_file=args.key_file)
    recorder = RecordingClient(api)
    planner = Planner(recorder, text, parallel=False)
    frozen = {
        "instruction": text,
        "subtasks": copy.deepcopy(planner.tasks),
        "memory": copy.deepcopy(row["memory"]),
        "progress": copy.deepcopy(row["progress"]),
        "history": frozen_history(trace, args.step),
        "odometry": odometry,
        "evidence": copy.deepcopy(row["evidence"]),
        "candidates": copy.deepcopy(row["candidates"]),
    }
    source_root = Path(__file__).resolve().parents[1]
    report = {
        "kind": "frozen_development_decision_api_microbenchmark",
        "model": args.model,
        "source_trace": str(trace_path), "source_split": "val_seen", "source_step": args.step,
        "odometry_source": odometry_source,
        "source_trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "code_sha256": {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
                        for name in ("spatialvln/planner.py", "spatialvln/api.py", "scripts/benchmark_branches.py")},
        "frozen_input": frozen, "frozen_input_sha256": digest(frozen),
        "decomposition_calls_excluded_from_trials": copy.deepcopy(api.calls),
        "warmup_rounds": args.warmup, "measured_repeats": args.repeats,
        "trials": [], "complete": False,
        "interpretation": "Measures W/R decision latency only; does not measure episode runtime or SR.",
    }
    try:
        for round_index in range(args.warmup + args.repeats):
            warmup = round_index < args.warmup
            # Alternate pair order to limit provider load/time-of-day bias.
            modes = ("serial", "parallel") if round_index % 2 == 0 else ("parallel", "serial")
            for mode in modes:
                planner.parallel = mode == "parallel"
                planner.memory = copy.deepcopy(frozen["memory"])
                planner.progress = copy.deepcopy(frozen["progress"])
                planner.history = copy.deepcopy(frozen["history"])
                planner.tasks = copy.deepcopy(frozen["subtasks"])
                planner.odometry = copy.deepcopy(frozen["odometry"])
                call_start, request_start = len(api.calls), len(recorder.requests)
                begin = time.perf_counter()
                decision = planner.decide(copy.deepcopy(frozen["evidence"]), copy.deepcopy(frozen["candidates"]))
                elapsed = time.perf_counter() - begin
                calls = copy.deepcopy(api.calls[call_start:])
                trial = {
                    "round": round_index, "warmup": warmup, "mode": mode,
                    "seconds": elapsed, "decision": decision, "api_calls": calls,
                    "token_usage": token_totals(calls),
                    "prompt_hashes": sorted(recorder.requests[request_start:], key=lambda v: (v["stage"], v["prompt_sha256"])),
                }
                report["trials"].append(trial)
                write_json(args.output, report)
                print(json.dumps({"mode": mode, "warmup": warmup, "seconds": round(elapsed, 3),
                                  "waypoint": decision["waypoint"]["action"],
                                  "region": decision["region"]["action"]}), flush=True)
        trials = [t for t in report["trials"] if not t["warmup"]]
        summary = {}
        for mode in ("serial", "parallel"):
            durations = [t["seconds"] for t in trials if t["mode"] == mode]
            summary[mode] = {"mean_seconds": statistics.mean(durations),
                             "median_seconds": statistics.median(durations), "runs": len(durations)}
        summary["mean_latency_speedup"] = summary["serial"]["mean_seconds"] / summary["parallel"]["mean_seconds"]
        pairs = []
        for round_index in range(args.warmup, args.warmup + args.repeats):
            pair = {t["mode"]: t for t in trials if t["round"] == round_index}
            a, b = pair["serial"], pair["parallel"]
            pairs.append({"round": round_index,
                          "identical_prompts": a["prompt_hashes"] == b["prompt_hashes"],
                          "waypoint_agreement": a["decision"]["waypoint"]["action"] == b["decision"]["waypoint"]["action"],
                          "region_agreement": a["decision"]["region"]["action"] == b["decision"]["region"]["action"]})
        summary["paired_checks"] = pairs
        report.update({"summary": summary, "complete": True})
    except Exception as error:
        # Deliberately do not serialize provider responses, request headers or key paths.
        report["error_type"] = type(error).__name__
        raise
    finally:
        planner.close()
        write_json(args.output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
