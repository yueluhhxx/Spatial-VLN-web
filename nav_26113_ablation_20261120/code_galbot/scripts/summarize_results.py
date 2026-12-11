#!/usr/bin/env python3
"""Read saved run artifacts and write CSV/Markdown reports outside the runs.

Reads only config.json, summary.json, and per-episode result/trace/error.json.
It never imports the simulator or opens a dataset, goal, or reference trajectory.
Multiple runs must have the same dataset hash, split and ordered episode IDs.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path


METRICS = {"sr": "success", "osr": "oracle_success", "spl": "spl",
           "ne": "navigation_error", "ndtw": "ndtw", "tl": "trajectory_length"}
PHASES = ("perception", "waypoints", "reasoning", "execution", "probe")
BASE_COLUMNS = ["run", "episode_id", "status", "invalid_reasons", "termination",
                *METRICS, "episode_seconds", "observed_step_seconds", "high_level_steps",
                "primitive_actions", "api_calls", "api_attempts_recorded", "input_tokens",
                "output_tokens", "total_tokens", "api_seconds_sum", "conflicts", "probes",
                "probe_skipped", "probe_return_failures", "collisions", "collision_motion_events"]
BASE_COLUMNS += ["phase_" + phase + "_seconds" for phase in PHASES]


def object_or_empty(value):
    return value if isinstance(value, dict) else {}


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read_json(path, optional=False):
    path = Path(path)
    if optional and not path.exists():
        return None
    return json.loads(path.read_text())


def summarize(values):
    values = sorted(float(v) for v in values if finite(v))
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "sum": None}
    position = 0.95 * (len(values) - 1)
    low, high = math.floor(position), math.ceil(position)
    p95 = values[low] + (values[high] - values[low]) * (position - low)
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": p95, "sum": sum(values)}


def usage_total(calls, field):
    if not isinstance(calls, list):
        return None
    if not calls:
        return 0
    values = [object_or_empty(c.get("usage")).get(field) for c in calls if isinstance(c, dict)]
    return sum(values) if len(values) == len(calls) and all(finite(v) for v in values) else None


def validate_metrics(result):
    reasons = []
    metrics = result.get("metrics")
    if not isinstance(metrics, dict):
        return ["missing_metrics"]
    for key in ("success", "oracle_success", "spl", "navigation_error"):
        if not finite(metrics.get(key)):
            reasons.append("invalid_" + key)
    if reasons:
        return reasons
    sr, osr, spl = (metrics[k] for k in ("success", "oracle_success", "spl"))
    if sr not in (0, 1) or osr not in (0, 1):
        reasons.append("episode_success_must_be_binary")
    if not -1e-8 <= spl <= sr + 1e-8 <= osr + 2e-8 <= 1 + 3e-8:
        reasons.append("violates_SPL_le_SR_le_OSR")
    if metrics["navigation_error"] < 0:
        reasons.append("negative_navigation_error")
    if "ndtw" in metrics and (not finite(metrics["ndtw"]) or not 0 <= metrics["ndtw"] <= 1):
        reasons.append("invalid_ndtw")
    if sr and metrics.get("stop_called") is False:
        reasons.append("success_without_stop")
    if not finite(result.get("episode_seconds")) or result["episode_seconds"] < 0:
        reasons.append("invalid_episode_seconds")
    return reasons


def episode_row(run, episode_id, label):
    directory = run / "episodes" / episode_id
    row = {key: None for key in BASE_COLUMNS}
    row.update({"run": label, "episode_id": episode_id, "status": "missing", "invalid_reasons": ""})
    warnings, result, trace = [], None, None
    for filename in ("result.json", "trace.json"):
        path = directory / filename
        if not path.exists():
            continue
        try:
            value = read_json(path)
            if filename == "result.json":
                if not isinstance(value, dict):
                    raise ValueError("result must be an object")
                result = value
            else:
                if not isinstance(value, list) or any(not isinstance(v, dict) for v in value):
                    raise ValueError("trace must be a list of objects")
                trace = value
        except (ValueError, OSError):
            warnings.append("unreadable_" + filename)
    if result is not None:
        row["status"] = "complete" if result.get("status") == "complete" else "incomplete"
        if str(result.get("episode_id")) != episode_id:
            warnings.append("episode_id_mismatch")
        if row["status"] == "complete":
            warnings.extend(validate_metrics(result))
        row["termination"] = result.get("termination")
        metrics = result.get("metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}
        for short, key in METRICS.items():
            row[short] = metrics.get(key) if finite(metrics.get(key)) else None
        for key in ("episode_seconds", "high_level_steps"):
            row[key] = result.get(key) if finite(result.get(key)) else None
        row["primitive_actions"] = metrics.get("primitive_actions") if finite(metrics.get("primitive_actions")) else None
        row["collisions"] = result.get("collision_count") if finite(result.get("collision_count")) else None
        timing = result.get("timing", {})
        if isinstance(timing, dict):
            for phase, seconds in timing.items():
                if finite(seconds):
                    row["phase_" + phase + "_seconds"] = seconds
        calls = result.get("api_calls")
        if isinstance(calls, list):
            calls = [c for c in calls if isinstance(c, dict)]
            row["api_calls"] = len(calls)
            row["api_attempts_recorded"] = sum(c.get("attempts", 1) for c in calls if finite(c.get("attempts", 1)))
            row["api_seconds_sum"] = sum(c.get("seconds", 0) for c in calls if finite(c.get("seconds", 0)))
        for token in ("input_tokens", "output_tokens", "total_tokens"):
            row[token] = usage_total(calls, token)
    elif (directory / "error.json").exists():
        row["status"] = "error"
    elif trace is not None:
        row["status"] = "incomplete"
    if trace is not None:
        row["conflicts"] = sum(bool(object_or_empty(t.get("decision")).get("conflict")) for t in trace)
        row["probes"] = sum("outbound" in object_or_empty(t.get("probe")) for t in trace)
        row["probe_skipped"] = sum("skipped" in object_or_empty(t.get("probe")) for t in trace)
        row["probe_return_failures"] = sum(bool(t.get("probe_return_failed")) for t in trace)
        row["collision_motion_events"] = sum(bool(object_or_empty(t.get("motion")).get("collision")) +
                                             bool(object_or_empty(object_or_empty(t.get("probe")).get("outbound")).get("collision")) for t in trace)
        if all(finite(t.get("seconds")) for t in trace):
            row["observed_step_seconds"] = sum(t["seconds"] for t in trace)
        if row["high_level_steps"] is None:
            row["high_level_steps"] = len(trace)
    if warnings:
        row["status"] = "invalid"
        row["invalid_reasons"] = ";".join(warnings)
    return row, result


def config_projection(config):
    # Report configuration differences without copying authentication locations or secrets.
    excluded = {"output", "manifest", "dataset", "scene_root", "resume", "key_file"}
    sensitive = ("secret", "password", "authorization", "api_key", "access_token", "credential", "bearer")
    return {k: v for k, v in config.items()
            if k not in excluded and not any(word in k.lower() for word in sensitive)}


def load_run(path, label):
    path = Path(path).resolve()
    config = read_json(path / "config.json")
    manifest = config.get("manifest")
    if not isinstance(manifest, dict) or not manifest.get("episode_ids"):
        raise ValueError(str(path) + ": config.json needs a frozen episode manifest")
    ids = [str(i) for i in manifest["episode_ids"]]
    if len(ids) != len(set(ids)):
        raise ValueError(str(path) + ": duplicate manifest episode IDs")
    dataset_hash = config.get("dataset_sha256", manifest.get("dataset_sha256"))
    if (config.get("dataset_sha256") and manifest.get("dataset_sha256") and
            config["dataset_sha256"] != manifest["dataset_sha256"]):
        raise ValueError(str(path) + ": config and manifest dataset hashes disagree")
    if not dataset_hash or not manifest.get("split"):
        raise ValueError(str(path) + ": missing dataset hash/split; comparison would be ambiguous")
    run_warnings = []
    try:
        summary = read_json(path / "summary.json", optional=True) or {}
        if not isinstance(summary, dict):
            raise ValueError("summary must be an object")
    except (ValueError, OSError):
        summary = {}
        run_warnings.append("unreadable_summary.json")
    rows, backends = [], {"perception_backend": set(), "waypoint_backend": set()}
    for episode_id in ids:
        row, result = episode_row(path, episode_id, label)
        rows.append(row)
        if result:
            for backend in backends:
                if backend in result:
                    backends[backend].add(canonical(result[backend]))
    complete = [row for row in rows if row["status"] == "complete"]
    fields = sorted(set(BASE_COLUMNS + [key for row in rows for key in row]))
    statistics_by_field = {field: summarize([row.get(field) for row in complete]) for field in fields
                           if field not in ("run", "episode_id", "status", "termination", "invalid_reasons")}
    observed_resources = {field: summarize([row.get(field) for row in rows]) for field in statistics_by_field
                          if field not in METRICS}
    counts = Counter(row["status"] for row in rows)
    wall = summary.get("wall_seconds_this_invocation")
    wall = wall if finite(wall) else None
    resumed = summary.get("resumed_episodes")
    new_count = summary.get("newly_executed")
    aggregate = {
        "run": label, "directory": str(path), "requested": len(ids), "valid_complete": len(complete),
        "invalid": counts["invalid"], "error": counts["error"], "incomplete": counts["incomplete"],
        "missing": counts["missing"], "not_valid_complete": len(ids) - len(complete),
        "successful_episodes": sum(row["sr"] for row in complete),
        "observed_successes_over_requested": sum(row["sr"] for row in complete) / len(ids),
        "evaluation_complete": len(complete) == len(ids), "statistics_complete_only": statistics_by_field,
        "statistics_observed_resources": observed_resources,
        "wall_seconds_this_invocation": wall, "newly_executed": new_count, "resumed_episodes": resumed,
        "invocation_wall_seconds_per_requested": wall / len(ids) if wall is not None else None,
        "invocation_wall_seconds_per_new_episode": wall / new_count if wall is not None and finite(new_count) and new_count > 0 else None,
        "full_batch_wall_seconds_verified": wall if wall is not None and resumed == 0 and new_count == len(ids) and len(complete) == len(ids) else None,
    }
    public = config_projection(config)
    backend_values = {key: [json.loads(value) for value in sorted(values)] for key, values in backends.items()}
    cache = {key: value for key, value in public.items() if "cache" in key.lower()}
    for backend, values in backend_values.items():
        for value in values:
            if isinstance(value, dict):
                cache.update({backend + "." + key: item for key, item in value.items() if "cache" in key.lower()})
    return {"label": label, "cohort": {"dataset_sha256": dataset_hash, "split": manifest["split"], "episode_ids": ids},
            "config_sha256": sha256(path / "config.json"), "config": public,
            "warnings": run_warnings,
            "backends": backend_values, "cache": cache or {"status": "not_recorded"},
            "rows": rows, "aggregate": aggregate}


def paired_comparison(baseline, other):
    rows = []
    numeric = [*METRICS, "episode_seconds", "api_calls", "total_tokens", "conflicts", "probes", "collisions"]
    left = {row["episode_id"]: row for row in baseline["rows"]}
    right = {row["episode_id"]: row for row in other["rows"]}
    for episode_id in baseline["cohort"]["episode_ids"]:
        a, b = left[episode_id], right[episode_id]
        valid = a["status"] == b["status"] == "complete"
        row = {"baseline": baseline["label"], "comparison": other["label"], "episode_id": episode_id,
               "baseline_status": a["status"], "comparison_status": b["status"], "paired_valid": valid}
        for key in numeric:
            row["baseline_" + key], row["comparison_" + key] = a.get(key), b.get(key)
            row["delta_" + key] = b[key] - a[key] if valid and finite(a.get(key)) and finite(b.get(key)) else None
        rows.append(row)
    differences = []
    for category in ("config", "backends", "cache"):
        a, b = baseline[category], other[category]
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                differences.append({"category": category, "field": key,
                                    "baseline": a.get(key), "comparison": b.get(key)})
    return {"baseline": baseline["label"], "comparison": other["label"], "rows": rows,
            "paired_valid": sum(row["paired_valid"] for row in rows), "differences": differences,
            "paired_mean_deltas": {key: summarize([row["delta_" + key] for row in rows])["mean"] for key in numeric}}


def csv_write(path, rows, preferred=()):
    keys = list(preferred)
    keys += sorted({key for row in rows for key in row} - set(keys))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: canonical(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def fmt(value, digits=2):
    return ("%." + str(digits) + "f") % value if finite(value) else "—"


def escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(runs, comparisons):
    n = len(runs[0]["cohort"]["episode_ids"])
    lines = ["# Spatial-VLN 运行对比", "", "相同冻结清单：%s，%d 条 episode。所有数据来自保存的运行产物，未读取目标或参考路径。" %
             (runs[0]["cohort"]["split"], n), "",
             "SR/OSR/SPL/nDTW 使用 0–1 比例。质量均值仅计算有效完成项；缺失、错误和无效项单独计数。`成功/N` 是已观察成功数占预定样本数的下界，部分运行不能当作完整评测。", "",
             "| Run | 有效/N | 错误/无效/未完成或缺失 | 成功/N | SR | OSR | SPL | NE(m) | nDTW |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run in runs:
        a = run["aggregate"]; s = a["statistics_complete_only"]
        lines.append("| %s | %d/%d | %d/%d/%d | %d/%d | %s | %s | %s | %s | %s |" % (
            escape(run["label"]), a["valid_complete"], n, a["error"], a["invalid"], a["incomplete"]+a["missing"],
            a["successful_episodes"], n, *(fmt(s[k]["mean"]) for k in ("sr", "osr", "spl", "ne", "ndtw"))))
    lines += ["", "| Run | 自身延迟 mean / median / p95 (s) | 本次调用墙钟(s) | 墙钟/预定N(s) | API完成调用 / tokens | 冲突 / 探测 / 碰撞 |",
              "|---|---:|---:|---:|---:|---:|"]
    for run in runs:
        a = run["aggregate"]; s = a["statistics_observed_resources"]
        lines.append("| %s | %s / %s / %s | %s | %s | %s / %s | %s / %s / %s |" % (
            escape(run["label"]), *(fmt(s["episode_seconds"][k]) for k in ("mean", "median", "p95")),
            fmt(a["wall_seconds_this_invocation"]), fmt(a["invocation_wall_seconds_per_requested"]),
            fmt(s["api_calls"]["sum"], 0), fmt(s["total_tokens"]["sum"], 0),
            *(fmt(s[k]["sum"], 0) for k in ("conflicts", "probes", "collisions"))))
    lines += ["", "自身延迟来自 episode_seconds，包含该 worker 首次模型加载、感知排队、API 和动作，排除最终指标计算。墙钟包含进程启动和最终指标计算，排除独立感知服务的启动。墙钟/N 是并发摊销时间，不是 episode 自身延迟；续跑场景中本次调用墙钟不是完整批次总时长。", "",
              "资源统计涵盖所有已有记录（包括错误/未完成项可见的开销），不同字段的已知样本数可能不同。API 数量与 token 仅涵盖保存的调用记录；失败请求未记录的用量不可推断。碰撞为 primitive collision_count；若缺失则留空，CSV 另外保留高层动作碰撞事件数。各字段样本量、阶段耗时 mean/median/p95 见 summary.csv 和 report.json。", ""]
    for run in runs:
        a = run["aggregate"]
        lines.append("- `%s`：缓存=%s；后端=%s。" % (escape(run["label"]), escape(canonical(run["cache"])), escape(canonical(run["backends"]))))
        if run["warnings"]:
            lines.append("  产物警告：%s。" % "; ".join(run["warnings"]))
        invalid = [r for r in run["rows"] if r["status"] != "complete"]
        if invalid:
            lines.append("  未纳入完整指标均值：%s。" % "; ".join("%s:%s%s" % (r["episode_id"], r["status"], " ("+r["invalid_reasons"]+")" if r["invalid_reasons"] else "") for r in invalid))
        missing_ndtw = a["valid_complete"] - a["statistics_complete_only"]["ndtw"]["n"]
        if missing_ndtw:
            lines.append("  nDTW 在 %d 个有效完成项中缺失。" % missing_ndtw)
    for comparison in comparisons:
        lines += ["", "## %s → %s" % (escape(comparison["baseline"]), escape(comparison["comparison"])), "",
                  "共同有效完成 %d/%d；以下差值均为后者−前者。配置或后端改变时，差异不能全部归因于并行优化。" % (comparison["paired_valid"], n), ""]
        if comparison["differences"]:
            for change in comparison["differences"]:
                old, new = canonical(change["baseline"]), canonical(change["comparison"])
                if max(len(old), len(new)) > 200:
                    old, new = old[:197]+"…", new[:197]+"…"
                lines.append("- `%s.%s`：`%s` → `%s`" % (change["category"], change["field"], escape(old), escape(new)))
        else:
            lines.append("- 已记录的配置、后端及缓存字段一致。")
        means = comparison["paired_mean_deltas"]
        lines += ["", "配对平均变化：SR %s；SPL %s；NE %s m；自身延迟 %s s。" % tuple(fmt(means[k]) for k in ("sr", "spl", "ne", "episode_seconds")), "",
                  "| Episode | 前/后状态 | ΔSR | ΔSPL | ΔNE(m) | Δ自身延迟(s) | Δ冲突 | Δ探测 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in comparison["rows"]:
            lines.append("| %s | %s / %s | %s | %s | %s | %s | %s | %s |" % (
                row["episode_id"], row["baseline_status"], row["comparison_status"],
                *(fmt(row["delta_" + k]) for k in ("sr", "spl", "ne", "episode_seconds", "conflicts", "probes"))))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--labels", help="Comma-separated names in the same order as runs")
    parser.add_argument("--output", type=Path, help="New report directory (never a run directory)")
    args = parser.parse_args()
    labels = args.labels.split(",") if args.labels else [p.resolve().name for p in args.runs]
    if len(labels) != len(args.runs) or len(set(labels)) != len(labels):
        parser.error("Provide one distinct label per run, using --labels if basenames repeat")
    runs = [load_run(path, label) for path, label in zip(args.runs, labels)]
    if any(run["cohort"] != runs[0]["cohort"] for run in runs[1:]):
        parser.error("Runs have different frozen manifests, splits, or dataset hashes; comparison refused")
    if args.output:
        output = args.output.resolve()
    else:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        signature = hashlib.sha256(canonical([str(p.resolve()) for p in args.runs]).encode()).hexdigest()[:8]
        output = Path("/raid/data/lu_ckpt/spatialvln/reports") / (stamp + "_" + signature)
    if any(output == p.resolve() or p.resolve() in output.parents for p in args.runs):
        parser.error("Report output must be outside the input run directories")
    if output.exists() and any(output.iterdir()):
        parser.error("Report output directory is nonempty; choose a new directory")
    output.mkdir(parents=True, exist_ok=True)
    comparisons = [paired_comparison(runs[0], other) for other in runs[1:]]
    rows = [row for run in runs for row in run["rows"]]
    csv_write(output / "per_episode.csv", rows, BASE_COLUMNS)
    flattened = []
    for run in runs:
        aggregate = run["aggregate"]
        row = {key: value for key, value in aggregate.items() if key not in ("statistics_complete_only", "statistics_observed_resources")}
        for field, stats in aggregate["statistics_complete_only"].items():
            row.update({field+"_"+stat: value for stat, value in stats.items()})
        for field, stats in aggregate["statistics_observed_resources"].items():
            row.update({"observed_"+field+"_"+stat: value for stat, value in stats.items()})
        flattened.append(row)
    csv_write(output / "summary.csv", flattened, ("run", "requested", "valid_complete", "not_valid_complete"))
    paired = [row for comparison in comparisons for row in comparison["rows"]]
    csv_write(output / "paired_changes.csv", paired, ("baseline", "comparison", "episode_id", "paired_valid"))
    (output / "comparison.md").write_text(markdown(runs, comparisons))
    report = {"format_version": 1, "source_script_sha256": sha256(__file__), "runs": runs, "comparisons": comparisons}
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(str(output / "comparison.md"))


if __name__ == "__main__":
    main()
