#!/usr/bin/env python3
"""Compare saved fixed-20 navigation cycles, never wall-time throughput.

Read-only posthoc reporting: no simulator, model, API, dataset, goal or reference
trajectory is opened. All timing comes from trace[*].seconds; all quality
metrics come from saved result.json. Reports must be outside both input runs.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re


HELPER_PATH = Path(__file__).with_name("summarize_results.py")
_SPEC = importlib.util.spec_from_file_location("step_latency_result_helpers", HELPER_PATH)
HELPERS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(HELPERS)
BUDGET_KEYS = ("max_steps", "max_actions", "max_probe_actions", "max_stalled_steps", "controller", "exploration")
METRICS = ("sr", "osr", "spl", "ne")
LAUNCHER_PROVENANCE_KEYS = (
    "started_utc", "finished_utc", "end_to_end_seconds", "kind", "launcher_pid",
    "start_source", "elapsed_clock", "started_utc_source", "scope", "observed_from_utc",
    "observed_exit", "finish_detection_interval_seconds", "poll_interval_seconds",
    "end_to_end_lower_bound_seconds", "end_to_end_upper_bound_seconds",
    "process_start_ticks", "clock_ticks_per_second", "exit_code_source", "exit_code",
    "service_cleanup_waited", "source_sha256", "root", "output", "workers",
    "perception_gpus", "region_gpus", "simulator_gpu", "invocation_id",
    "source_sha256_before", "source_sha256_after", "launcher_sha256_before",
    "launcher_sha256_after", "source_unchanged", "exit_status", "wrapper_exit_status",
    "output_ownership_verified", "timing_wrapper_sha256", "cost_aggregation",
)


def number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def stats(values):
    return HELPERS.summarize([value for value in values if number(value)])


def read(path, sources, optional=False):
    path = Path(path)
    if optional and not path.exists():
        return None
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def cohort(config):
    if not isinstance(config, dict):
        raise ValueError("Run config must be an object")
    manifest = config.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError("A frozen manifest is required")
    if not isinstance(manifest.get("episode_ids"), list):
        raise ValueError("Frozen manifest episode_ids must be a list")
    ids = [str(value) for value in manifest.get("episode_ids", [])]
    if len(ids) != 20 or len(set(ids)) != 20 or any(Path(eid).name != eid or eid in (".", "..") for eid in ids):
        raise ValueError("Expected exactly 20 unique safe episode IDs")
    dataset = config.get("dataset_sha256", manifest.get("dataset_sha256"))
    reference = config.get("reference_sha256")
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in (dataset, reference)):
        raise ValueError("Dataset and reference SHA256 are required; reference contents are never read")
    if manifest.get("dataset_sha256") not in (None, dataset) or not manifest.get("split"):
        raise ValueError("Manifest dataset hash/split is missing or inconsistent")
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {"manifest": manifest, "manifest_canonical_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "episode_ids": ids, "dataset_sha256": dataset,
            "reference_sha256": reference, "split": manifest["split"]}


def attempt_costs(run, sources):
    """Keep timing domains separate; never add copied ledgers or API logs."""
    warnings, invocations = [], []
    ledger = run/"invocations.jsonl"
    if ledger.exists():
        raw = ledger.read_bytes(); sources[str(ledger)] = hashlib.sha256(raw).hexdigest()
        try:
            invocations = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if any(not isinstance(row, dict) for row in invocations):
                raise ValueError("Invalid invocation row")
        except ValueError:
            invocations = []; warnings.append("invalid_invocations.jsonl")
    if not invocations:
        warnings.append("missing_or_empty_invocation_ledger")
    if any(not number(row.get("wall_seconds")) or not number(row.get("newly_executed")) for row in invocations):
        warnings.append("incomplete_invocation_timing_or_attempt_count")
    archive_prefixes = []
    for path in sorted((run/"attempt_archive").glob("*/invocations.jsonl")):
        raw = path.read_bytes(); sources[str(path)] = hashlib.sha256(raw).hexdigest()
        try:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            matches = rows == invocations[:len(rows)]
        except ValueError:
            matches = False
        archive_prefixes.append({"path": str(path), "matches_current_ledger_prefix": matches, "counted_again": False})
        if not matches:
            warnings.append("unverified_archive_ledger:"+str(path.relative_to(run)))
    failed_count = sum(len(row["errors"]) for row in invocations if isinstance(row.get("errors"), list))
    if any(not isinstance(row.get("errors"), list) for row in invocations):
        warnings.append("invocation_failure_count_incomplete")
    try:
        operational = read(run/"operational_timing.json", sources, optional=True)
    except (ValueError, OSError):
        operational = None; warnings.append("invalid_operational_timing.json")
    timers = operational.get("invocations", []) if isinstance(operational, dict) else []
    if not isinstance(timers, list):
        timers = []; warnings.append("invalid_operational_invocations")
    timer_sources = [str(run/"operational_timing.json") for _ in timers]
    if not timers:
        timers = []
        for path in sorted(run.glob("launcher_timing*.json")):
            try:
                timers.append(read(path, sources))
                timer_sources.append(str(path))
            except (ValueError, OSError):
                warnings.append("invalid_launcher_timing:"+path.name)
    unique, launcher_records = {}, []
    for timer, timer_source in zip(timers, timer_sources):
        record = {key: timer[key] for key in LAUNCHER_PROVENANCE_KEYS if isinstance(timer, dict) and key in timer}
        record.update(source_file=timer_source, counted_in_total=False)
        launcher_records.append(record)
        if not isinstance(timer, dict) or not timer.get("started_utc") or not timer.get("finished_utc") or not number(timer.get("end_to_end_seconds")):
            warnings.append("incomplete_launcher_timing"); continue
        key = (timer["started_utc"], timer["finished_utc"])
        record["counted_in_total"] = key not in unique
        if key in unique and unique[key] != timer["end_to_end_seconds"]:
            warnings.append("conflicting_duplicate_launcher_timing")
        unique[key] = timer["end_to_end_seconds"]
    finished = sum(unique.values()) if unique else None
    if finished is None:
        warnings.append("missing_finished_launcher_timing")
    if isinstance(operational, dict) and number(operational.get("active_end_to_end_seconds")):
        if finished is None or abs(finished-operational["active_end_to_end_seconds"]) > .01:
            warnings.append("operational_total_mismatch")
    failed_records = []
    for path in sorted(run.rglob("failed_attempt.json")):
        try:
            value = read(path, sources)
            if not isinstance(value, dict):
                raise ValueError("failed attempt is not an object")
            record = {"path": str(path.relative_to(run)), "sha256": sources[str(path)],
                      "archived": "attempt_archive" in path.parts}
            for key in ("elapsed_seconds", "elapsed_before_cleanup_seconds", "cleanup_seconds",
                        "completed_high_level_steps", "primitive_actions"):
                record[key] = value.get(key) if number(value.get(key)) else None
            record["elapsed_scope"] = value.get("elapsed_scope", "legacy elapsed_seconds may exclude cleanup")
            failed_records.append(record)
        except (ValueError, OSError):
            warnings.append("unreadable_failed_attempt:"+str(path.relative_to(run)))
    archives = sorted(str(path.relative_to(run)) for path in (run/"episodes").glob("*/attempt_archive/*") if path.is_dir())
    legacy_archives = sorted(str(path.relative_to(run)) for path in (run/"attempt_archive").glob("*") if path.is_dir())
    return {"runner_invocations": len(invocations),
            "invocation_ledger_present": ledger.is_file(),
            "internal_cost_provenance_available": bool(invocations and unique and not warnings),
            "new_episode_attempts_recorded": sum(row.get("newly_executed", 0) for row in invocations if number(row.get("newly_executed"))),
            "failed_attempts_reported_by_invocations": failed_count,
            "runner_invocation_wall_seconds": stats(row.get("wall_seconds") for row in invocations),
            "finished_launcher_records": len(unique), "finished_launcher_seconds": finished,
            "launcher_timing_records": launcher_records,
            "failed_attempt_records": failed_records, "per_episode_attempt_archives": archives,
            "legacy_run_archives": legacy_archives, "archived_ledger_prefix_checks": archive_prefixes,
            "recorded_failed_or_restarted_attempts": bool(failed_count or failed_records or archives or legacy_archives),
            "warnings": warnings,
            "scope": "Launcher wall, runner wall and individual worker attempt elapsed are separate overlapping domains. Never sum them together or divide them into step latency. Launcher provenance and polling bounds are retained; process exit, including a legacy scope mentioning cleanup, does not by itself establish that GPU services have exited. Archived cumulative ledgers are not counted again. Legacy snapshots may duplicate attempts, so failed records are listed without summing them. External startup-failure directories and unrecorded costs are not inferred."}


def load_run(path, label):
    path = Path(path).resolve(); sources = {}
    config = read(path/"config.json", sources)
    frozen = cohort(config)  # Validate path components before helper accesses episodes.
    base = HELPERS.load_run(path, label)
    warnings = list(base["warnings"])
    try:
        summary = read(path/"summary.json", sources, optional=True)
    except (ValueError, OSError):
        summary = None
    steps, episodes = [], []
    for saved in base["rows"]:
        eid = saved["episode_id"]; directory = path/"episodes"/eid
        row = {"run": label, "episode_id": eid, "result_status": saved["status"],
               "termination": saved["termination"], "episode_seconds": saved["episode_seconds"],
               "saved_high_level_steps": saved["high_level_steps"], "primitive_actions": saved["primitive_actions"],
               **{key: saved[key] for key in METRICS}}
        try:
            result = read(directory/"result.json", sources, optional=True)
        except (ValueError, OSError):
            result = None
        if isinstance(result, dict) and result.get("status") == "error":
            row["result_status"] = "error"
        reasons, local = [], []
        if saved["invalid_reasons"]:
            reasons.append(saved["invalid_reasons"])
        try:
            trace = read(directory/"trace.json", sources, optional=True)
            if not isinstance(trace, list) or any(not isinstance(item, dict) for item in trace):
                raise ValueError("trace must be a list of objects")
        except (ValueError, OSError):
            trace = []; reasons.append("missing_or_invalid_trace")
        for index, item in enumerate(trace):
            seconds = item.get("seconds")
            if not number(seconds):
                reasons.append("invalid_seconds_at_%d" % index)
            if "step" in item and (type(item["step"]) is not int or item["step"] != index):
                reasons.append("invalid_step_index_at_%d" % index)
            probe = item.get("probe") if isinstance(item.get("probe"), dict) else {}
            failed_return = item.get("probe_return_failed") is True
            local.append({"run": label, "episode_id": eid, "trace_index": index,
                          "seconds": seconds if number(seconds) else None,
                          "saved_step_present": "step" in item,
                          "actual_probe": "outbound" in probe or failed_return,
                          "probe_skipped": "skipped" in probe, "failed_probe_return": failed_return,
                          "stop": item.get("executed_action") == "stop"})
        if saved["status"] == "complete":
            if type(saved["high_level_steps"]) is not int or saved["high_level_steps"] != len(trace):
                reasons.append("result_trace_step_count_mismatch")
            if not trace:
                reasons.append("complete_episode_has_no_cycles")
            if number(saved["episode_seconds"]) and sum(item["seconds"] or 0 for item in local) > saved["episode_seconds"]+1e-6:
                reasons.append("trace_time_exceeds_episode_time")
        eligible = saved["status"] == "complete" and not reasons
        for item in local:
            item["valid_completed_episode"] = eligible
        row.update({"trace_rows": len(trace), "valid_timed_rows": sum(item["seconds"] is not None for item in local),
                    "step_seconds": stats(item["seconds"] for item in local),
                    "step_mean_seconds": stats(item["seconds"] for item in local)["mean"],
                    "probes": sum(item["actual_probe"] for item in local),
                    "nonprobe_steps": sum(not item["actual_probe"] for item in local),
                    "stop_steps": sum(item["stop"] for item in local),
                    "failed_probe_returns": sum(item["failed_probe_return"] for item in local),
                    "timing_valid_complete": eligible, "timing_issues": reasons})
        episodes.append(row); steps.extend(local)
    complete = [row for row in episodes if row["timing_valid_complete"]]
    groups = {"all_current_saved_cycles": steps,
              "valid_completed_episode_cycles": [row for row in steps if row["valid_completed_episode"]],
              "probe_cycles": [row for row in steps if row["actual_probe"]],
              "nonprobe_cycles": [row for row in steps if not row["actual_probe"]],
              "stop_subset": [row for row in steps if row["stop"]],
              "failed_return_subset": [row for row in steps if row["failed_probe_return"]]}
    finalized = (isinstance(summary, dict) and summary.get("evaluation_complete") is True
                 and summary.get("requested") == summary.get("completed") == 20
                 and not summary.get("errors")
                 and summary.get("episode_ids", frozen["episode_ids"]) == frozen["episode_ids"])
    if not finalized:
        warnings.append("missing_or_incomplete_final_summary")
    costs = attempt_costs(path, sources)
    return {"label": label, "directory": str(path), "cohort": frozen, "requested": 20,
            "result_status_counts": dict(Counter(row["result_status"] for row in episodes)),
            "valid_metric_episodes": base["aggregate"]["valid_complete"], "valid_timing_episodes": len(complete),
            "all_20_current_episodes_complete": len(complete) == 20 and finalized,
            "metrics_completed_only": {key: base["aggregate"]["statistics_complete_only"][key] for key in METRICS},
            "observed_successes": base["aggregate"]["successful_episodes"],
            "successes_over_requested_lower_bound": base["aggregate"]["observed_successes_over_requested"],
            "groups": {key: dict(stats(row["seconds"] for row in values), recorded_cycles=len(values)) for key, values in groups.items()},
            "episode_equal_weight_mean_steps_completed_only": stats(row["step_mean_seconds"] for row in complete),
            "termination_counts": dict(Counter(str(row["termination"]) for row in episodes)),
            "episodes": episodes, "steps": steps, "config": base["config"], "backends": base["backends"],
            "cache": base["cache"], "attempt_costs": costs, "warnings": warnings, "sources_sha256": sources,
            "metric_rows_for_pairing": base["rows"]}


def compare(baseline, candidate):
    if baseline["cohort"] != candidate["cohort"]:
        raise ValueError("Frozen 20-episode manifest, dataset, split or reference SHA differs; comparison refused")
    paired = []
    for left, right in zip(baseline["episodes"], candidate["episodes"]):
        valid = left["timing_valid_complete"] and right["timing_valid_complete"]
        row = {"episode_id": left["episode_id"], "paired_valid": valid,
               "baseline_status": left["result_status"], "candidate_status": right["result_status"],
               "baseline_step_mean": left["step_mean_seconds"], "candidate_step_mean": right["step_mean_seconds"],
               "baseline_steps": left["trace_rows"], "candidate_steps": right["trace_rows"],
               "delta_step_mean": right["step_mean_seconds"]-left["step_mean_seconds"] if valid else None}
        for key in (*METRICS, "primitive_actions", "probes", "stop_steps", "failed_probe_returns"):
            row["baseline_"+key], row["candidate_"+key] = left[key], right[key]
            row["delta_"+key] = right[key]-left[key] if valid and number(left[key]) and number(right[key]) else None
        paired.append(row)
    # Reuse the existing safe configuration/backend/cache difference projection.
    adapted = [dict(run, rows=run["metric_rows_for_pairing"]) for run in (baseline, candidate)]
    differences = HELPERS.paired_comparison(*adapted)["differences"]
    blockers = []
    for run in (baseline, candidate):
        source_hash = run["config"].get("source_sha256")
        if not isinstance(source_hash, str) or re.fullmatch(r"[0-9a-f]{64}", source_hash) is None:
            blockers.append(run["label"]+": missing or invalid runtime source SHA256")
        if not run["all_20_current_episodes_complete"]:
            blockers.append(run["label"]+": fewer than 20 finalized valid complete timing records")
        if run["attempt_costs"]["recorded_failed_or_restarted_attempts"]:
            blockers.append(run["label"]+": failed/restarted attempts require a separate operational-cost assessment")
        if run["attempt_costs"]["warnings"]:
            blockers.append(run["label"]+": incomplete or inconsistent attempt timing provenance")
    for key in BUDGET_KEYS:
        if key not in baseline["config"] or key not in candidate["config"] or baseline["config"][key] != candidate["config"][key]:
            blockers.append("missing or changed navigation budget/semantics: "+key)
    before = baseline["groups"]["valid_completed_episode_cycles"]["mean"]
    after = candidate["groups"]["valid_completed_episode_cycles"]["mean"]
    if not number(before) or before <= 0 or not number(after):
        blockers.append("weighted completed-cycle means unavailable")
    eligible = not blockers
    valid = [row for row in paired if row["paired_valid"]]
    # Delta statistics may be negative; use the existing finite-value helper.
    return {"requested_episode_pairs": 20, "completed_timing_pairs": len(valid), "paired_episodes": paired,
            "paired_episode_equal_weight_delta_seconds": HELPERS.summarize(row["delta_step_mean"] for row in valid),
            "paired_quality_mean_deltas": {key: HELPERS.summarize(row["delta_"+key] for row in valid)["mean"] for key in METRICS},
            "paired_subset_only": len(valid) != 20,
            "primary": {"scope": "Observed trace-cycle mean on the full frozen cohort, weighted by each run's actual cycle count",
                        "eligible": eligible, "blockers": blockers,
                        "baseline_weighted_mean_seconds": before, "candidate_weighted_mean_seconds": after,
                        "target_ratio": .5, "target_reference_seconds": before*.5 if number(before) else None,
                        "candidate_over_baseline": after/before if eligible else None,
                        "observed_target_met": after <= before*.5 if eligible else None},
            "configuration_differences": differences,
            "limits": ["Episodes are paired; individual steps are not same-input pairs because trajectories, captions, decisions and step counts may change.",
                       "A lower weighted mean can reflect a different probe/STOP/action mixture; compare SR/OSR/SPL/NE and per-episode means alongside it.",
                       "Hardware, workers, service placement, cache state, provider load and generated text may differ; configuration differences do not establish causal speedups.",
                       "Observed latency target, when eligible, is descriptive for these runs; it is not proof of unchanged navigation quality or overall task completion."]}


def markdown(report):
    comparison = report["comparison"]; primary = comparison["primary"]
    lines = ["# 固定 20 条单步延迟对照", "", "按 trace 中每个实际循环计时；STOP、探查和返回失败均保留。不是 episode_seconds/步数，也不是 wall/步数。", "",
             "| 运行 | 有效时序episode/20 | 有效完成循环数 | 每循环 mean/median/P95(s) | episode等权均值(s) | SR/OSR/SPL/NE（完成项） |", "|---|---:|---:|---|---:|---|"]
    notes = []
    for run in report["runs"]:
        values = run["groups"]["valid_completed_episode_cycles"]
        lines.append("| %s | %d/20 | %d | %s | %s | %s |" % (
            run["label"], run["valid_timing_episodes"], values["n"],
            "/".join(HELPERS.fmt(values[key], 4) for key in ("mean", "median", "p95")),
            HELPERS.fmt(run["episode_equal_weight_mean_steps_completed_only"]["mean"], 4),
            "/".join(HELPERS.fmt(run["metrics_completed_only"][key]["mean"], 4) for key in METRICS)))
        notes.append("%s：结果状态 %s；已观察成功 %s/20；当前全部已记录的 probe/nonprobe/STOP/返回失败循环数 %s；source SHA256=%s；失败与墙钟见 report.json.runs[*].attempt_costs，不能加到单步均值。" % (
            run["label"], HELPERS.canonical(run["result_status_counts"]), run["observed_successes"],
            "/".join(str(run["groups"][key]["recorded_cycles"]) for key in ("probe_cycles", "nonprobe_cycles", "stop_subset", "failed_return_subset")),
            run["config"].get("source_sha256", "missing")))
    lines += [""]+notes+["", "共同有效时序 %d/20；配对 episode 均值变化为 %s s。少于20时仅为完成子集。" % (
        comparison["completed_timing_pairs"], HELPERS.fmt(comparison["paired_episode_equal_weight_delta_seconds"]["mean"], 4)),
        "减半阈值为基线实测加权均值的一半：%s s。" % HELPERS.fmt(primary["target_reference_seconds"], 4)]
    if primary["eligible"]:
        lines.append("完整冻结清单的观测延迟目标：%s；候选/基线均值比 %s。此结论不自动证明导航质量保持或整体任务完成。" % (
            "达到" if primary["observed_target_met"] else "未达到", HELPERS.fmt(primary["candidate_over_baseline"], 4)))
    else:
        lines += ["当前不允许判定减半目标：", ""]+["- "+reason for reason in primary["blockers"]]
    lines += ["", "配置/后端差异见 report.json.comparison.configuration_differences；步数、探查、STOP、动作数、质量变化见 paired_episodes.csv。不同轨迹的第k步并非同输入配对；平均时间会随行为组成变化。", "",
              "launcher_timing_records 保留计时来源、轮询误差与结束范围；启动脚本退出不证明感知服务已经全部释放资源。launcher/runner 墙钟均不参与单步均值。", "",
              "trace.seconds 使用对应 source SHA256 的实际循环计时边界，通常涵盖观察、CWP、过滤、记忆/进度、W/R、必要探查与真实动作。初始化/分解另计；历史版本的日志写盘及失败返回清理边界可能不同，不能假设逐项完全等价。失败当前trace只作为已观察资源另列；归档尝试与当前完成项不混算。"]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = [args.baseline.resolve(), args.candidate.resolve()]
    if paths[0] == paths[1]:
        parser.error("Provide two distinct saved runs")
    output = (args.output or Path("/raid/data/lu_ckpt/spatialvln/reports")/
              ("step_latency_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))).resolve()
    if output.exists() or any(output == path or path in output.parents for path in paths):
        parser.error("Choose a fresh report directory outside both runs")
    try:
        runs = [load_run(path, label) for path, label in zip(paths, ("baseline", "candidate"))]
        comparison = compare(*runs)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    script_sources = {"compare_step_latency.py": Path(__file__).read_bytes(),
                      "summarize_results.py": HELPER_PATH.read_bytes()}
    source_records = {name: {"path": "script_sources/"+name,
                             "sha256": hashlib.sha256(raw).hexdigest()}
                      for name, raw in script_sources.items()}
    report = {"format_version": 1, "scope": "saved_fixed20_trace_cycle_latency", "runs": runs,
              "comparison": comparison, "script_sha256": source_records["compare_step_latency.py"]["sha256"],
              "helper_sha256": source_records["summarize_results.py"]["sha256"],
              "script_sources": source_records, "generated_utc": datetime.now(timezone.utc).isoformat()}
    output.mkdir(parents=True)
    (output/"script_sources").mkdir()
    for name, raw in script_sources.items():
        target = output/"script_sources"/name
        with target.open("xb") as stream:
            stream.write(raw)
        target.chmod(0o444)
    HELPERS.csv_write(output/"steps.csv", [row for run in runs for row in run["steps"]])
    HELPERS.csv_write(output/"episodes.csv", [row for run in runs for row in run["episodes"]])
    HELPERS.csv_write(output/"paired_episodes.csv", comparison["paired_episodes"])
    (output/"report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    (output/"comparison.md").write_text(markdown(report))
    print(str(output/"comparison.md"))


if __name__ == "__main__":
    main()
