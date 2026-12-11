#!/usr/bin/env python3
"""Export read-only figures from config/summary/episode result snapshots.

No simulator, dataset, trace, trajectory, API log or GPU access is required.
Missing outcomes are shown explicitly and never converted into zero latency.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


PHASES = ("perception", "reasoning", "probe", "execution", "waypoints", "other")
STATUS = {
    "complete_success": ("Complete: SR=1", "#238b45"),
    "complete_failure": ("Complete: SR=0", "#cb181d"),
    "error": ("Execution error", "#e69500"),
    "incomplete": ("Incomplete / no final result", "#756bb1"),
    "not_run": ("Not run: no episode artifacts", "#969696"),
    "invalid": ("Invalid result", "#252525"),
}


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_snapshot(path, sources, optional=False):
    path = Path(path)
    if optional and not path.exists():
        sources.append({"path": str(path), "present": False})
        return None
    raw = path.read_bytes()
    sources.append({"path": str(path), "present": True, "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()})
    return json.loads(raw)


def phase_breakdown(result):
    """Non-overlapping stage totals; nested queue time is deliberately ignored."""
    elapsed, timing = result.get("episode_seconds"), result.get("timing")
    if not number(elapsed) or elapsed < 0 or not isinstance(timing, dict):
        return None, "missing_or_invalid_elapsed_or_timing"
    stages = {}
    for phase in PHASES[:-1]:
        value = timing.get(phase)
        if not number(value) or value < 0:
            return None, "missing_or_invalid_stage_" + phase
        stages[phase] = float(value)
    remainder = float(elapsed) - sum(stages.values())
    if remainder < -1e-6:
        return None, "stage_sum_exceeds_episode_seconds"
    stages["other"] = max(0., remainder)
    return stages, None


def load_run(run):
    run = Path(run).resolve()
    sources, warnings = [], []
    config = read_snapshot(run / "config.json", sources)
    if not isinstance(config, dict) or not isinstance(config.get("manifest"), dict):
        raise ValueError("config.json must contain a frozen manifest")
    manifest = config["manifest"]
    ids = manifest.get("episode_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError("Frozen manifest must contain a nonempty episode_ids list")
    ids = [str(value) for value in ids]
    if len(set(ids)) != len(ids) or any(Path(value).name != value or value in (".", "..") for value in ids):
        raise ValueError("Frozen episode IDs must be unique directory names")
    try:
        summary = read_snapshot(run / "summary.json", sources, optional=True) or {}
        if not isinstance(summary, dict):
            raise ValueError("summary is not an object")
    except (OSError, ValueError):
        summary = {}
        warnings.append("summary.json unreadable; errors not recorded in result files remain incomplete")
    errors = {str(row["episode_id"]) for row in summary.get("errors", [])
              if isinstance(row, dict) and "episode_id" in row}
    if summary.get("episode_ids") is not None and [str(i) for i in summary["episode_ids"]] != ids:
        raise ValueError("summary.json episode order differs from the frozen manifest")
    rows = []
    for episode_id in ids:
        folder = run / "episodes" / episode_id
        row = {"episode_id": episode_id, "status": "not_run", "success": None,
               "episode_seconds": None, "phase_seconds": None, "warnings": []}
        try:
            result = read_snapshot(folder / "result.json", sources, optional=True)
        except (OSError, ValueError):
            result = None
            row["status"] = "invalid"
            row["warnings"].append("unreadable_result.json")
        if result is None:
            if row["status"] != "invalid":
                row["status"] = ("error" if episode_id in errors else
                                 "incomplete" if folder.exists() else "not_run")
            rows.append(row)
            continue
        if not isinstance(result, dict):
            row["status"] = "invalid"
            row["warnings"].append("result_is_not_an_object")
            rows.append(row)
            continue
        metrics = result.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        success, elapsed = metrics.get("success"), result.get("episode_seconds")
        row["termination"] = result.get("termination")
        if number(elapsed) and elapsed >= 0:
            row["episode_seconds"] = float(elapsed)
        if str(result.get("episode_id")) != episode_id:
            row["warnings"].append("episode_id_mismatch")
        if result.get("status") == "complete":
            if not number(success) or success not in (0, 1):
                row["warnings"].append("invalid_success")
            else:
                row["success"] = int(success)
            if row["episode_seconds"] is None:
                row["warnings"].append("invalid_episode_seconds")
            if success == 1 and metrics.get("stop_called") is False:
                row["warnings"].append("success_without_stop")
            row["status"] = ("invalid" if row["warnings"] else
                             "complete_success" if success == 1 else "complete_failure")
        else:
            row["status"] = "error" if result.get("status") == "error" or episode_id in errors else "incomplete"
            if row["warnings"]:
                row["status"] = "invalid"
        stages, problem = phase_breakdown(result)
        if row["status"].startswith("complete_") and problem is None:
            row["phase_seconds"] = stages
        row["phase_exclusion_reason"] = (problem if problem else
                                         None if row["phase_seconds"] is not None else "episode_not_valid_complete")
        if problem:
            row["warnings"].append(problem)
        timing = result.get("timing", {})
        row["ignored_nested_timing_seconds"] = timing.get("perception_queue") if isinstance(timing, dict) else None
        rows.append(row)
    eligible = [row for row in rows if row["phase_seconds"] is not None]
    counts = {status: sum(row["status"] == status for row in rows) for status in STATUS}
    public_keys = ("model", "workers", "gpu", "parallel_branches", "controller", "exploration",
                   "max_actions", "max_steps", "max_probe_actions", "max_stalled_steps", "source_sha256")
    return {
        "run": str(run), "run_name": run.name, "sources": sources, "warnings": warnings,
        "manifest": {"episode_ids": ids, "split": manifest.get("split"),
                     "dataset_sha256": config.get("dataset_sha256", manifest.get("dataset_sha256"))},
        "configuration": {key: config[key] for key in public_keys if key in config},
        "rows": rows, "status_counts": counts, "requested": len(ids),
        "stage_mean_denominator": len(eligible),
        "mean_stage_seconds": {phase: statistics.mean(row["phase_seconds"][phase] for row in eligible)
                               for phase in PHASES} if eligible else None,
        "stage_excluded_episode_ids": [row["episode_id"] for row in rows if row["phase_seconds"] is None],
        "wall_seconds_this_invocation": summary.get("wall_seconds_this_invocation"),
        "newly_executed": summary.get("newly_executed"), "resumed_episodes": summary.get("resumed_episodes"),
        "definitions": {
            "latency": "Own episode_seconds, including first-worker model initialization and queue time; not batch wall time / N; excludes final metric computation.",
            "stage_mean": "Only valid completed episodes with all five measured stage times and a nonnegative residual; includes both SR=0 and SR=1. Denominator and excluded IDs are explicit.",
            "other": "episode_seconds minus perception, reasoning, probe, execution, waypoints; includes initialization, decomposition and bookkeeping outside those timers.",
            "probe": "All timed conflict exploration, including exploration reasoning, extra perception, physical outward/return motion, fusion and rethink.",
            "perception_queue": "Server queue diagnostic. Serial mode nests it in perception/probe; staged mode may overlap CWP/filter. Never add it to the disjoint phase totals.",
            "missing": "No result is never plotted as zero latency. A missing episode directory means no recorded start; an existing directory without result is incomplete unless summary records an error.",
            "sources": "Only config.json, summary.json and per-episode result.json contents are read. Directory existence is checked; no trace, dataset, goal, trajectory or API log is opened.",
        },
    }


def draw_figures(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    rows, total = report["rows"], report["requested"]
    counts = report["status_counts"]
    completed = counts["complete_success"] + counts["complete_failure"]
    caption = ("Requested %d | completed %d (SR=1: %d, SR=0: %d) | errors %d | incomplete %d | not run %d | invalid %d" %
               (total, completed, counts["complete_success"], counts["complete_failure"], counts["error"],
                counts["incomplete"], counts["not_run"], counts["invalid"]))
    fig, axis = plt.subplots(figsize=(max(10, total*.52), 6.6))
    known = [row["episode_seconds"]/60 for row in rows if row["episode_seconds"] is not None]
    ymax = max(known or [1.]) * 1.20
    for index, row in enumerate(rows):
        seconds, color = row["episode_seconds"], STATUS[row["status"]][1]
        if seconds is None:
            axis.scatter(index, .02*ymax, color=color, marker="x", s=60, zorder=4)
            axis.text(index, .055*ymax, "N/A", ha="center", va="bottom", fontsize=8, rotation=90)
        else:
            axis.bar(index, seconds/60, color=color, width=.72,
                     hatch=None if row["status"].startswith("complete_") else "//")
            axis.text(index, seconds/60 + .015*ymax, "%.1f" % (seconds/60), ha="center", fontsize=8)
    axis.set_ylim(0, max(ymax, .1))
    axis.set_xticks(range(total), [row["episode_id"] for row in rows], rotation=45, ha="right")
    axis.set_xlabel("Episode ID (frozen manifest order)")
    axis.set_ylabel("Own episode latency (minutes)")
    fig.suptitle(report["run_name"] + " — per-episode latency", y=.985)
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in STATUS.values()],
               loc="upper center", bbox_to_anchor=(.5, .945), ncol=3, fontsize=9, frameon=False)
    fig.text(.5, .035, caption + "\nN/A means unavailable, not zero. Episode latency is distinct from batch wall-clock throughput.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, .84))
    for extension in ("png", "pdf"):
        fig.savefig(output / ("episode_latency." + extension), dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 6.2))
    means, denominator = report["mean_stage_seconds"], report["stage_mean_denominator"]
    if means is not None:
        values = [means[phase] for phase in PHASES]
        axis.bar(PHASES, values, color=["#377eb8", "#984ea3", "#ff7f00", "#4daf4a", "#a65628", "#999999"])
        for index, value in enumerate(values):
            axis.text(index, value + max(values + [1.])*.02, "%.1f" % value, ha="center")
        axis.set_ylim(0, max(values + [1.])*1.20)
        mean_total = sum(values)
        subtitle = "Sum = mean own latency %.1f s; valid timing records %d/%d requested" % (mean_total, denominator, total)
    else:
        axis.set_xticks(range(len(PHASES)), PHASES)
        axis.text(.5, .5, "No completed episode has a valid complete timing breakdown.",
                  transform=axis.transAxes, ha="center")
        subtitle = "No stage mean available; valid timing records 0/%d requested" % total
    axis.set_ylabel("Mean non-overlapping time (seconds)")
    axis.set_title(report["run_name"] + " — stage latency\n" + subtitle)
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    excluded = report["stage_excluded_episode_ids"]
    exclusion_text = "Stage mean excludes %d episodes: %s" % (len(excluded), ", ".join(excluded) if excluded else "none")
    fig.text(.5, .035, caption + "\n" + exclusion_text +
             "\nQueue time is already in perception/probe. Other is the residual; no missing episode is assigned zero time.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .15, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(output / ("mean_stage_times." + extension), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return matplotlib.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    now = datetime.now(timezone.utc)
    output = (args.output or Path("/raid/data/lu_ckpt/spatialvln/reports") /
              (now.strftime("%Y%m%dT%H%M%SZ") + "_plots_" + run.name)).resolve()
    if output == run or run in output.parents:
        parser.error("Output must be outside the input run directory")
    try:
        report = load_run(run)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    report["matplotlib_version"] = draw_figures(report, output)
    report.update({"generated_at_utc": now.isoformat(), "output_directory": str(output),
                   "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "artifacts": ["episode_latency.png", "episode_latency.pdf",
                                 "mean_stage_times.png", "mean_stage_times.pdf"]})
    (output / "plot_metadata.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(str(output))


if __name__ == "__main__":
    main()
