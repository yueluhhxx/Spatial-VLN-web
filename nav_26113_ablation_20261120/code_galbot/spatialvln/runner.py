"""Fixed-manifest R2R-CE evaluation with process-isolated simulation."""
import argparse
import copy
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from spatialvln.api import APIError, ArkClient
from spatialvln.controller import Controller
from spatialvln.planner import Planner, consistent, region_of
from spatialvln.pipeline import prepare_observation, observe_probe_during_return


ATTENTION_BACKENDS = ("eager", "sdpa", "flash_safe", "flash_vision", "flash_prefill")
PERCEPTION_RUNTIME_KEYS = ("attention_backend", "inference_optimizations", "perception_batch_size")
STEP_STAGE_NAMES = ("perception", "waypoints", "reasoning", "execution", "probe")
API_USAGE_SCOPE = "all_attempts_in_attempt_records; missing provider usage remains unknown"
TRANSIENT_API_ERRORS = ("Ark connection, timeout, or invalid JSON response",
                        "Ark HTTP 408", "Ark HTTP 429", "Ark HTTP 500",
                        "Ark HTTP 502", "Ark HTTP 503", "Ark HTTP 504")

# One frozen configuration per review ablation. The 400- and 210-rollout jobs
# select arms by name; no outcome-dependent policy changes are permitted.
ABLATION_ARMS = {
    "M0": (False, False, False, "off", "current", "return"),
    "M1": (True, True, True, "off", "current", "return"),
    "M2": (False, False, False, "conflict", "current", "return"),
    "M3": (True, True, True, "conflict", "current", "return"),
    "S1": (False, True, True, "conflict", "current", "return"),
    "S2": (True, False, True, "conflict", "current", "return"),
    "S3": (True, True, False, "conflict", "current", "return"),
    "E1": (True, True, True, "random", "random", "return"),
    "E2": (True, True, True, "always", "random", "return"),
    "E3": (True, True, True, "conflict", "random", "return"),
    "E4": (True, True, True, "conflict", "current", "continue"),
}
RANDOM_PROBE_PROBABILITY = 0.34  # Fixed from the archived 100-episode diagnostic.


def arm_settings(name):
    semantic_filter, door_evidence, region_memory, trigger, target, return_mode = ABLATION_ARMS[name]
    return {"semantic_filter": semantic_filter, "door_evidence": door_evidence,
            "region_memory": region_memory, "trigger": trigger, "target": target,
            "return_mode": return_mode}


def finish_step_telemetry(row, timing_before, timing_after, action_index_end, collision_count_end):
    """Add disjoint caller-owned intervals and actual action/collision counters.

    This records an already completed step; the caller retains its original
    clock boundary. Queue and overlapping RPC/model durations are diagnostics,
    not additional stages. Observation/JPEG and bookkeeping time is unassigned.
    """
    row["stage_seconds"] = {name: timing_after[name]-timing_before[name]
                            for name in STEP_STAGE_NAMES}
    row["action_index_end"] = action_index_end
    row["collision_count_end"] = collision_count_end


def implementation_sha256():
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def stable_perception_identity(health, source_sha256):
    """Freeze model/code settings, excluding PID, cache path and live counters."""
    if (not isinstance(health, dict) or not isinstance(source_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None
            or health.get("source_sha256") != source_sha256):
        raise ValueError("Perception service source_sha256 differs from runner implementation")
    if type(health.get("max_new_tokens")) is not int or health["max_new_tokens"] != 90:
        raise ValueError("Perception service must preserve max_new_tokens=90")
    backend = health.get("backend")
    if (not isinstance(backend, dict) or any(not isinstance(backend.get(key), str) or not backend[key]
            for key in ("descriptor", "tagger", "grounding", "input"))):
        raise ValueError("Perception service must identify all three model backends")
    match = re.search(r":tokens([0-9]+):batch", backend["descriptor"])
    if match is None or int(match.group(1)) != health["max_new_tokens"]:
        raise ValueError("Perception max_new_tokens disagrees with descriptor identity")
    if (type(health.get("batch_size")) is not int or health["batch_size"] < 1
            or not isinstance(health.get("device"), str) or not health["device"]
            or type(health.get("stream_semantics")) is not bool):
        raise ValueError("Incomplete stable perception service metadata")
    return {key: copy.deepcopy(health[key]) for key in
            ("source_sha256", "max_new_tokens", "batch_size", "device", "stream_semantics", "backend")}


def freeze_perception_services(config, ports, source_sha256):
    """Read each loopback service once before saving the immutable CLI config."""
    from spatialvln.perception_service import RemotePerception
    identities = {}
    for port in dict.fromkeys(ports):
        service = RemotePerception(port)
        try:
            validate_perception_runtime(dict(config, perception_port=port), service.backend)
            identities[str(port)] = stable_perception_identity(service.backend, source_sha256)
        finally:
            service.close()
    return identities


def validate_perception_runtime(config, health):
    """Reject a service that differs from the frozen run configuration."""
    if config.get("staged_perception", False) and (
            not isinstance(health, dict) or health.get("stream_semantics") is not True):
        raise ValueError("Staged perception requires a service with stream_semantics=True")
    present = [key in config for key in PERCEPTION_RUNTIME_KEYS]
    if (not any(present) and "perception_identities" not in config
            and "fixed_kv_cache" not in config and "fp32_k_cache" not in config
            and "region_devices_by_port" not in config):
        return None  # Compatibility for older direct callers/CPU fixtures only.
    if not all(present):
        raise ValueError("Incomplete expected perception runtime configuration")
    expected_backend, expected_memory, expected_batch = (config[key] for key in PERCEPTION_RUNTIME_KEYS)
    expected_kv = config.get("fixed_kv_cache", False)
    expected_fp32 = config.get("fp32_k_cache", False)
    if (expected_backend not in ATTENTION_BACKENDS or type(expected_memory) is not bool
            or type(expected_batch) is not int or expected_batch < 1 or type(expected_kv) is not bool
            or type(expected_fp32) is not bool
            or (expected_fp32 and (not expected_kv or expected_backend != "flash_prefill"))):
        raise ValueError("Invalid expected perception runtime configuration")
    if not isinstance(health, dict) or not isinstance(health.get("backend"), dict):
        raise ValueError("Perception health must contain descriptor backend metadata")
    identity = health["backend"].get("descriptor")
    match = re.fullmatch(r"SpatialBot-3B-v2:.+:tokens[0-9]+:batch([1-9][0-9]*):"
                         r"(eager|sdpa|flash_safe|flash_vision|flash_prefill)(:generation_memory_v1)?(:fixed_kv_v1)?(:fp32_k_v1)?",
                         identity) if isinstance(identity, str) else None
    if match is None:
        raise ValueError("Perception descriptor identity must record batch, backend and memory mode")
    identity_batch, actual_backend, memory_marker, kv_marker, fp32_marker = match.groups()
    actual_kv = kv_marker is not None
    actual_fp32 = fp32_marker is not None
    actual_batch, actual_memory = health.get("batch_size"), memory_marker is not None
    if type(actual_batch) is not int or actual_batch != int(identity_batch):
        raise ValueError("Perception health batch_size disagrees with descriptor identity")
    if ((actual_backend, actual_memory, actual_batch, actual_kv, actual_fp32)
            != (expected_backend, expected_memory, expected_batch, expected_kv, expected_fp32)):
        raise ValueError("Perception service backend, memory mode, KV cache or batch size differs from frozen configuration")
    region_devices = config.get("region_devices_by_port", {})
    if not isinstance(region_devices, dict):
        raise ValueError("Expected region devices must be a port-to-device mapping")
    expected_region = region_devices.get(str(config.get("perception_port")))
    actual_region = health["backend"].get("region_device")
    actual_region_descriptor = health["backend"].get("region_descriptor")
    region_protocol = health["backend"].get("region_parallel_protocol")
    if expected_region is None:
        if actual_region is not None or actual_region_descriptor is not None or region_protocol is not None:
            raise ValueError("Unexpected parallel region descriptor")
    elif (not isinstance(expected_region, str) or re.fullmatch(r"cuda:[0-9]+", expected_region) is None
          or expected_region == health.get("device") or actual_region != expected_region
          or actual_region_descriptor != identity or region_protocol != "region_parallel_v1"):
        raise ValueError("Parallel region device or descriptor differs from frozen configuration")
    runtime = {"attention_backend": actual_backend, "inference_optimizations": actual_memory,
               "perception_batch_size": actual_batch, "fixed_kv_cache": actual_kv,
               "fp32_k_cache": actual_fp32, "region_device": actual_region,
               "descriptor_identity": identity,
               "stream_semantics": health.get("stream_semantics") is True}
    if "perception_identities" in config:
        frozen = config["perception_identities"]
        actual = stable_perception_identity(health, config.get("source_sha256"))
        if not isinstance(frozen, dict) or frozen.get(str(config.get("perception_port"))) != actual:
            raise ValueError("Perception service identity differs from frozen port configuration")
        runtime["stable_identity"] = actual
    return runtime


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def validate_completed_result(result, episode_id, require_ndtw=False):
    """Reject corrupt saved outcomes instead of silently selecting another attempt."""
    if not isinstance(result, dict) or not isinstance(result.get("metrics"), dict):
        raise ValueError("Saved completion must contain a metric object")
    if result.get("status") != "complete" or str(result.get("episode_id")) != str(episode_id):
        raise ValueError("Saved completion episode_id/status is invalid")
    metrics = result.get("metrics", {})
    required = ("success", "oracle_success", "spl", "navigation_error", "stop_called")
    if require_ndtw:
        required += ("ndtw", "sdtw")
    for key in required:
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Saved completion has missing/nonfinite metric: "+key)
    sr, osr, spl = (metrics[key] for key in ("success", "oracle_success", "spl"))
    if sr not in (0, 1) or osr not in (0, 1) or not 0 <= spl <= sr <= osr <= 1:
        raise ValueError("Saved completion violates SPL <= SR <= OSR")
    if metrics["stop_called"] not in (0, 1) or (sr and not metrics["stop_called"]):
        raise ValueError("Saved success requires a policy STOP")
    if metrics["navigation_error"] < 0:
        raise ValueError("Saved navigation error cannot be negative")
    if require_ndtw and any(not 0 <= metrics[key] <= 1 for key in ("ndtw", "sdtw")):
        raise ValueError("Saved trajectory similarity is out of range")
    seconds = result.get("episode_seconds")
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Saved completion has invalid elapsed time")


def archive_incomplete_attempt(directory):
    """Move prior attempt artifacts before restart, keeping request logs disjoint."""
    directory = Path(directory)
    if not directory.exists():
        return None
    entries = [entry for entry in directory.iterdir() if entry.name != "attempt_archive"]
    if not entries:
        return None
    archive_root = directory / "attempt_archive"
    archive_root.mkdir(exist_ok=True)
    sequence = 1
    while (archive_root / ("%03d" % sequence)).exists():
        sequence += 1
    destination = archive_root / ("%03d" % sequence)
    destination.mkdir()
    for entry in entries:
        shutil.move(str(entry), str(destination / entry.name))
    write_json(destination / "archive_metadata.json", {
        "reason": "incomplete execution resumed; completed navigation failures are never retried",
        "api_log_scope": "only this attempt; moved before opening the next append-mode log"})
    return destination


def is_transient_api_error(error):
    """Return true only for connectivity, throttling and retryable 5xx failures."""
    return isinstance(error, APIError) and any(marker in str(error) for marker in TRANSIENT_API_ERRORS)


def import_completed_results(source_output, output, episode_ids, dataset_hash, reference_hash):
    """Seed a fresh run with validated completions from a compatible prior run.

    A fresh config and source snapshot are still produced by the current run.
    Only complete episode directories are copied; failed/incomplete attempts are
    intentionally left behind so the current implementation owns every retry.
    """
    source_output, output = Path(source_output), Path(output)
    if not source_output.is_dir():
        raise ValueError("Completed-result import source does not exist")
    if source_output.resolve() == output.resolve():
        raise ValueError("Completed-result import source must differ from output")
    source_config_path = source_output / "config.json"
    if not source_config_path.is_file():
        raise ValueError("Completed-result import source lacks config.json")
    source_config = json.loads(source_config_path.read_text())
    source_manifest = source_config.get("manifest", {})
    if ([str(value) for value in source_manifest.get("episode_ids", [])] != list(episode_ids)
            or source_config.get("dataset_sha256") != dataset_hash
            or source_config.get("reference_sha256") != reference_hash):
        raise ValueError("Completed-result import source uses a different frozen evaluation cohort")
    imported = []
    for episode_id in episode_ids:
        source_episode = source_output / "episodes" / episode_id
        source_result = source_episode / "result.json"
        if not source_result.is_file():
            continue
        result = json.loads(source_result.read_text())
        if result.get("status") != "complete":
            continue
        validate_completed_result(result, episode_id, require_ndtw=True)
        destination = output / "episodes" / episode_id
        if destination.exists():
            raise ValueError("Fresh import destination already contains episode artifacts")
        shutil.copytree(source_episode, destination)
        imported.append(episode_id)
    write_json(output / "completed_result_import.json", {
        "source": str(source_output),
        "episode_ids": imported,
        "completed": len(imported),
        "scope": "validated complete episode directories only"})
    return set(imported)


def enrich(candidates, evidence, position, heading, visited, blocked):
    views = {v["view_index"]: v for v in evidence["views"]}
    result = []
    for raw in candidates:
        c = copy.deepcopy(raw)
        angle = heading+c["bearing"]
        target = np.asarray(position)+np.array([-math.sin(angle)*c["distance"],0,
                                               -math.cos(angle)*c["distance"]])
        c["visited_count"] = int(sum(np.linalg.norm(target[[0,2]]-p[[0,2]]) < .75 for p in visited))
        direction=(target-np.asarray(position))[[0,2]]/max(c["distance"],1e-8)
        c["recently_blocked"] = False
        for p in blocked[-12:]:
            offset=(p-np.asarray(position))[[0,2]]
            along=float(np.dot(offset,direction))
            lateral=float(np.linalg.norm(offset-along*direction))
            if -.05 <= along <= c["distance"]+.15 and lateral < .3:
                c["recently_blocked"] = True
        c["description"] = views[c["view_index"]]["description"]
        c["bearing_degrees"] = round(math.degrees(c["bearing"]), 1)
        c["region"] = region_of(c["bearing"])
        result.append(c)
    return result


_PREDICTOR = None


def run_episode(job):
    global _PREDICTOR
    # Keep simulator and CUDA contexts owned by this process.
    # Mesa otherwise makes every spawned worker race to create the same
    # /tmp/xdg-runtime-mesa-<uid> directory.  A lost mkdir race makes the
    # native EGL process abort and collapses the entire ProcessPoolExecutor.
    xdg_runtime = Path("/tmp") / ("spatialvln-xdg-%d" % os.getpid())
    xdg_runtime.mkdir(mode=0o700, exist_ok=True)
    xdg_runtime.chmod(0o700)
    os.environ["XDG_RUNTIME_DIR"] = str(xdg_runtime)
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from spatialvln.simulator import Simulation
    from spatialvln.waypoints import WaypointPredictor
    from spatialvln.perception_service import RemotePerception
    from spatialvln.evaluation import evaluate

    config, episode, reference = job
    episode_id = str(episode["episode_id"])
    scene_id = str(episode["scene_id"])
    scene_path = None
    out = Path(config["output"])/"episodes"/episode_id
    out.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    gpu = config["gpu"]
    client, sim, planner, perception = None, None, None, None
    failure_record, result, primary_error = None, None, None
    trace, visited, blocked = [], [], []
    probe_actions, stalled_steps = 0, 0
    stop, termination = False, "high_level_budget"
    timing = {"perception":0.,"waypoints":0.,"reasoning":0.,"execution":0.,"probe":0.,
              "perception_queue":0.}

    def save_trajectory(incomplete=False):
        if sim is None:
            return
        payload = {"episode_id": episode_id, "scene_id": scene_id,
                   "scene_path": scene_path, "positions": sim.positions,
                   "actions": sim.actions, "stop": stop}
        if incomplete:
            payload["incomplete"] = True
        write_json(out/"trajectory.json", payload)

    try:
        perception = RemotePerception(config["perception_port"])
        runtime = validate_perception_runtime(config, perception.backend)
        if runtime is not None:
            write_json(out/"perception_runtime.json", {
                "expected": dict({key: config[key] for key in PERCEPTION_RUNTIME_KEYS},
                                 fixed_kv_cache=config.get("fixed_kv_cache", False),
                                 fp32_k_cache=config.get("fp32_k_cache", False),
                                 region_devices_by_port=config.get("region_devices_by_port", {})), "actual": runtime})
        if _PREDICTOR is None:
            _PREDICTOR = WaypointPredictor(
                device=config.get("waypoint_device", "cuda:%d" % gpu))
        client = ArkClient(model=config["model"],key_file=config["key_file"],
                           audit_path=out/"api_requests.jsonl",trust_env=not config.get("api_direct", False),
                           timeout=config.get("api_timeout", 90), retries=config.get("api_retries", 3))
        scene = Path(config["scene_root"])/episode["scene_id"]
        if not scene.exists():
            scene = Path(config["scene_root"])/Path(episode["scene_id"]).relative_to("mp3d")
        scene_path = str(scene.resolve())
        write_json(out/"episode_metadata.json", {
            "episode_id": episode_id,
            "scene_id": scene_id,
            "scene_path": scene_path,
            "start_position": episode["start_position"],
            "start_rotation": episode["start_rotation"],
            "instruction": episode["instruction"]["instruction_text"],
            "trajectory_file": "trajectory.json",
            "trace_file": "trace.json"})
        sim = Simulation(scene, gpu_id=gpu, seed=config["seed"])
        sim.reset(episode["start_position"],episode["start_rotation"])
        _,initial_heading=sim.pose()
        controller = Controller(sim,max_actions=config["max_actions"]-1,
                                strategy=config["controller"])
        # The policy receives ONLY the instruction. Episode IDs, goals, paths,
        # shortest distances and outcome metrics are never passed to it.
        instruction = episode["instruction"]["instruction_text"]
        ablation_arm = config.get("ablation_arm", "M3")
        arm = arm_settings(ablation_arm)
        random_seed = int.from_bytes(hashlib.sha256(
            (str(config["seed"]) + ":" + episode_id + ":" + ablation_arm).encode()
        ).digest()[:8], "big")
        probe_rng = random.Random(random_seed)
        planner = Planner(client, instruction, parallel=config["parallel_branches"],
                          compact_filter=config.get("compact_filter", False),
                          filter_workers=config.get("filter_workers", 1),
                          sparse_filter=config.get("sparse_filter", False),
                          parallel_memory=config.get("parallel_memory", False),
                          semantic_filter=arm["semantic_filter"],
                          door_evidence=arm["door_evidence"],
                          region_memory=arm["region_memory"])
        motion = {"actual_distance":0,"heading_change_degrees":0,"initial_pose":True}
        for step in range(config["max_steps"]):
            if controller.remaining <= 0:
                termination = "primitive_budget"
                break
            step_start = time.monotonic()
            timing_before = timing.copy()
            action_index_start = len(sim.actions)
            collision_count_start = sim.collision_count
            client.set_context(step_index=step)
            pos, heading = sim.pose()
            visited.append(pos.copy())
            rgb, depth = sim.observe()
            from PIL import Image
            # A compact observation record supports visual debugging without
            # rendering privileged top-down maps or goal annotations.
            Image.fromarray(np.concatenate(list(rgb),axis=1)).save(out/("rgb_%03d.jpg" % step),quality=85)
            motion["physical_distance_m"]=round(sim.path_length,3)
            motion["heading_from_start_degrees"]=round(math.degrees((heading-initial_heading+math.pi)%(2*math.pi)-math.pi),1)
            raw, evidence, candidates, phases, overlap = prepare_observation(
                planner, perception, _PREDICTOR, rgb, depth, motion,
                staged=config.get("staged_perception", False))
            for name, seconds in phases.items():
                timing[name] += seconds
            timing["perception_queue"] += raw.get("service_queue_seconds",0.)
            t = time.monotonic()
            candidates = enrich(candidates,evidence,pos,heading,visited,blocked)
            decision = planner.decide(evidence,candidates)
            timing["reasoning"] += time.monotonic()-t
            row = {"step":step,"evidence":evidence,"candidates":candidates,
                   "position":pos.tolist(),"heading":float(heading),"heading_unit":"radians",
                   "action_index_start":action_index_start,"collision_count_start":collision_count_start,
                   "decision":decision,"memory":copy.deepcopy(planner.memory),
                   "odometry":copy.deepcopy(planner.odometry),
                   "progress":copy.deepcopy(planner.progress),
                   "observation_pipeline":overlap}
            selected = decision["waypoint"]["action"]
            commit_probe_target = None
            probe_remaining = config["max_probe_actions"]-probe_actions
            trigger = arm["trigger"]
            should_probe = (decision["conflict"] if trigger == "conflict" else
                            probe_rng.random() < RANDOM_PROBE_PROBABILITY if trigger == "random" else
                            trigger == "always")
            row["probe_trigger"] = {"policy": trigger, "fired": bool(should_probe),
                                    "probability": RANDOM_PROBE_PROBABILITY if trigger == "random" else None}
            if should_probe and config["exploration"] and probe_remaining < 26:
                row["probe"] = {"skipped":"Global exploration action budget exhausted"}
            if (should_probe and config["exploration"] and controller.remaining > 60
                    and probe_remaining >= 26):
                t = time.monotonic()
                probe_finished = None
                try:
                    if arm["target"] == "random":
                        possible = [w for w in candidates if w["distance"] >= .25
                                    and not w.get("recently_blocked", False)]
                        if possible:
                            probe = probe_rng.choice(possible)
                            direction = {"region": region_of(probe["bearing"]),
                                         "evidence": "Uniform random feasible waypoint"}
                        else:
                            # Use measured depth only; no privileged navmesh query.
                            ranges = []
                            for i in range(12):
                                d=depth[i,90:170,112:144]
                                valid=d[np.isfinite(d)&(d>.02)]
                                free=min(1.5,float(np.percentile(valid,10))-.4) if valid.size else 0
                                if free >= .25:
                                    ranges.append((free,i))
                            if ranges:
                                free,sector=probe_rng.choice(ranges)
                                probe={"id":"probe","bearing":math.radians(sector*30),"distance":free}
                                direction={"region":region_of(probe["bearing"]),
                                           "evidence":"Uniform random observed free-space sector"}
                            else:
                                probe={"id":"probe","bearing":0.,"distance":0.}
                                direction={"region":"front","evidence":"No feasible free-space target"}
                    else:
                        direction = planner.exploration_region(evidence,decision)
                        possible = [w for w in candidates if consistent(w,direction["region"])]
                        if possible:
                            probe = max(possible,key=lambda w:w["distance"])
                        else:
                            # Observation-derived occupancy fallback only; never query navmesh.
                            sectors = [i for i in range(12) if region_of(math.radians(i*30))==direction["region"]]
                            ranges = []
                            for i in sectors:
                                d=depth[i,90:170,112:144]
                                valid=d[np.isfinite(d)&(d>.02)]
                                ranges.append((min(1.5,float(np.percentile(valid,10))-.4) if valid.size else 0,i))
                            free,sector=max(ranges)
                            probe={"id":"probe","bearing":math.radians(sector*30),"distance":free}
                    outbound_budget = round(abs((probe["bearing"]+math.pi)%(2*math.pi)-math.pi)/math.radians(15)) + max(1,round(probe["distance"]/.25))
                    required_budget = (2*outbound_budget+25 if arm["return_mode"] == "return"
                                       else outbound_budget+25)
                    if probe["distance"] >= .25 and min(controller.remaining,probe_remaining) >= required_budget:
                        start_index=len(sim.actions)
                        episode_limit=controller.max_actions
                        controller.max_actions=min(episode_limit,start_index+probe_remaining)
                        try:
                            outbound=controller.execute(probe,
                                                        reserve=outbound_budget+24 if arm["return_mode"] == "return" else 24,
                                                        reversible=arm["return_mode"] == "return")
                            probe_position,probe_heading=sim.pose()
                            offset=probe_position-pos
                            pose_delta={"forward_m":float(-math.sin(heading)*offset[0]-math.cos(heading)*offset[2]),
                                        "left_m":float(-math.cos(heading)*offset[0]+math.sin(heading)*offset[2]),
                                        "heading_change_degrees":math.degrees((probe_heading-heading+math.pi)%(2*math.pi)-math.pi)}
                            outbound_actions = sim.actions[start_index:].copy()
                            if arm["return_mode"] == "continue":
                                extra, back, probe_prefiltered = None, None, None
                                probe_overlap = {"mode":"reobserve_next_step"}
                            else:
                                probe_rgb,probe_depth=sim.observe()
                                extra, back, probe_prefiltered, probe_overlap = observe_probe_during_return(
                                    planner, perception, probe_rgb, probe_depth,
                                    lambda: controller.return_probe(pos, heading, outbound_actions),
                                    staged=config.get("staged_perception", False))
                                if extra is not None:
                                    timing["perception_queue"] += extra.get("service_queue_seconds",0.)
                        finally:
                            controller.max_actions=episode_limit
                            probe_actions+=len(sim.actions)-start_index
                        planner.odometry["physical_distance_m"] = round(sim.path_length,3)
                        _,returned_heading=sim.pose()
                        planner.odometry["heading_from_start_degrees"] = round(math.degrees(
                            (returned_heading-initial_heading+math.pi)%(2*math.pi)-math.pi),1)
                        row["probe"]={"region":direction,"target":probe,"outbound":outbound,
                                      "return":back,"evidence":extra,
                                      "observation_pipeline":probe_overlap,
                                      "pose_delta":pose_delta,
                                      "cumulative_primitive_actions":probe_actions}
                        if arm["return_mode"] == "continue":
                            row["probe"]["return_mode"] = "continue_from_observed_pose"
                            planner.remember_action(probe, outbound)
                            motion={"probe":outbound,"actual_distance":outbound.get("actual_distance",0),
                                    "heading_change_degrees":outbound.get("heading_change_degrees",0),
                                    "note":"Reobserve and replan at the new pose; original waypoints are stale."}
                            probe_finished = time.monotonic()
                            timing["probe"] += probe_finished-t
                            row["seconds"]=probe_finished-step_start
                            finish_step_telemetry(row, timing_before, timing, len(sim.actions), sim.collision_count)
                            trace.append(row)
                            write_json(out/"trace.json",trace)
                            continue
                        if back["returned"]:
                            fused=planner.fuse_probe(evidence,extra,probe,outbound,back,
                                                    pose_delta=pose_delta, prefiltered=probe_prefiltered)
                            row["probe_fusion"]=fused
                            rethink=planner.waypoint(evidence,candidates,extra=fused)
                            selected=rethink["action"]
                            row["rethink"]=rethink
                            # The rethink expert has just judged the stopping
                            # condition from the real probe observation.  Since
                            # reversible CSE returned to the decision pose,
                            # repeat that same verified short motion before
                            # honoring STOP instead of stopping at the stale
                            # pre-probe pose.
                            if selected == "stop":
                                commit_probe_target = copy.deepcopy(probe)
                        else:
                            # Never execute original-frame waypoints after failed return.
                            row["probe_return_failed"]=True
                            motion={"probe":outbound,"return":back,"note":"Current pose differs; new perception required."}
                            # Finish both probe and step at the same instant;
                            # trace persistence belongs to neither interval.
                            probe_finished = time.monotonic()
                            timing["probe"] += probe_finished-t
                            row["seconds"]=probe_finished-step_start
                            finish_step_telemetry(row, timing_before, timing, len(sim.actions), sim.collision_count)
                            trace.append(row)
                            write_json(out/"trace.json",trace)
                            continue
                    else:
                        row["probe"]={"skipped":"No observed free-space point or insufficient episode/exploration budget for physical return"}
                finally:
                    if probe_finished is None:
                        timing["probe"] += time.monotonic()-t
            if selected == "stop" and commit_probe_target is not None:
                t = time.monotonic()
                commit_motion = controller.execute(commit_probe_target)
                timing["execution"] += time.monotonic()-t
                row["probe_commit"] = {"target": commit_probe_target,
                                       "motion": commit_motion,
                                       "basis": "STOP confirmed from the real probe observation"}
                row["motion"] = commit_motion
            if selected == "stop":
                stop,termination=True,"policy_stop"
                row["executed_action"]="stop"
                row["seconds"]=time.monotonic()-step_start
                finish_step_telemetry(row, timing_before, timing, len(sim.actions), sim.collision_count)
                trace.append(row)
                break
            target=next(c for c in candidates if c["id"]==selected)
            t=time.monotonic()
            motion=controller.execute(target)
            timing["execution"]+=time.monotonic()-t
            for obstruction in motion.get("blocked_directions",[]):
                blocked.append(np.asarray(obstruction["attempted_position"],dtype=float))
            planner.remember_action(target,motion)
            stalled_steps = stalled_steps+1 if motion["displacement"] < .05 else 0
            row.update({"executed_action":selected,"motion":motion,"seconds":time.monotonic()-step_start})
            finish_step_telemetry(row, timing_before, timing, len(sim.actions), sim.collision_count)
            trace.append(row)
            write_json(out/"trace.json",trace)
            print(json.dumps({"episode":episode_id,"step":step,"action":selected,
                              "moved":motion["actual_distance"],"seconds":round(row["seconds"],1)}),flush=True)
            if config["max_stalled_steps"] and stalled_steps >= config["max_stalled_steps"]:
                termination="stagnation_budget"
                break
        # Evaluation starts AFTER rollout; this module is the sole reader of goals/GT.
        rollout_seconds=time.monotonic()-begin
        write_json(out/"trace.json",trace)
        save_trajectory()
        metrics=evaluate(sim,episode,stop,reference,diagnostics_path=out/"evaluation_diagnostics.json")
        result={"episode_id":episode_id,"scene_id":scene_id,"scene_path":scene_path,
                "status":"complete","termination":termination,
                "metrics":metrics,"episode_seconds":rollout_seconds,"timing":timing,
                "high_level_steps":len(trace),"api_calls":client.calls,
                "api_usage_scope":API_USAGE_SCOPE,
                "collision_count":sim.collision_count,
                "exploration_count":sum("outbound" in row.get("probe",{}) for row in trace),
                "exploration_primitive_actions":probe_actions,
                "waypoint_backend":_PREDICTOR.metadata,
                "perception_backend":perception.backend}
        write_json(out/"trace.json",trace)
        save_trajectory()
        # Publish completion only after all owned resources close successfully.
        return result
    except Exception as error:
        primary_error = error
        # prepare_observation may fail after completing independent CWP/filter
        # intervals. Preserve those intervals without inventing interrupted time.
        completed_phases = getattr(error, "pipeline_completed_stage_seconds", {})
        for name in ("perception", "waypoints", "reasoning"):
            seconds = completed_phases.get(name, 0.)
            if isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds >= 0:
                timing[name] += seconds
        write_json(out/"trace.json",trace)
        if sim is not None:
            save_trajectory(incomplete=True)
        failure_record = {
            "episode_id": episode_id, "scene_id": scene_id, "scene_path": scene_path,
            "status": "error", "error": type(error).__name__,
            "elapsed_seconds": time.monotonic()-begin, "completed_stage_seconds": timing,
            "stage_timing_scope": "Completed timing intervals only; interrupted stage time remains in elapsed_seconds.",
            "api_calls": client.calls if client is not None else [],
            "api_usage_scope": API_USAGE_SCOPE,
            "primitive_actions": len(sim.actions) if sim is not None else 0,
            "collision_count": sim.collision_count if sim is not None else 0,
            "exploration_primitive_actions": probe_actions, "completed_high_level_steps": len(trace)}
        if hasattr(error, "probe_return_result"):
            failure_record["interrupted_probe_return"] = error.probe_return_result
        write_json(out/"failed_attempt.json", failure_record)
        raise
    finally:
        active_error = primary_error or sys.exc_info()[1]
        cleanup_started = time.monotonic()
        cleanup_errors = []
        # Each resource is attempted even when a previous close fails. Preserve
        # the original rollout exception instead of masking it with cleanup.
        for name, resource in (("perception", perception), ("planner", planner),
                               ("api", client), ("simulator", sim)):
            try:
                if resource is not None and hasattr(resource, "close"):
                    resource.close()
            except BaseException as error:
                cleanup_errors.append((name, error))
        cleanup_finished = time.monotonic()
        cleanup_seconds = cleanup_finished-cleanup_started
        attempt_wall_seconds = cleanup_finished-begin
        if cleanup_errors and failure_record is None:
            failure_record = {
                "episode_id": episode_id, "status": "error", "phase": "cleanup",
                "error": type(cleanup_errors[0][1]).__name__,
                "elapsed_seconds": cleanup_started-begin,
                "completed_stage_seconds": timing,
                "primitive_actions": len(sim.actions) if sim is not None else 0,
                "exploration_primitive_actions": probe_actions,
                "completed_high_level_steps": len(trace),
                "api_usage_scope": API_USAGE_SCOPE,
                "api_calls": client.calls if client is not None else []}
        if failure_record is not None:
            failure_record["elapsed_before_cleanup_seconds"] = failure_record["elapsed_seconds"]
            failure_record["cleanup_seconds"] = cleanup_seconds
            failure_record["elapsed_seconds"] = attempt_wall_seconds
            failure_record["elapsed_scope"] = "Includes cleanup and joining/cancelling this attempt's client work; does not preempt server GPU inference."
            if cleanup_errors:
                failure_record["cleanup_errors"] = [{"resource": name, "error": type(error).__name__}
                                                     for name, error in cleanup_errors]
            write_json(out/"failed_attempt.json", failure_record)
        if result is not None:
            result.update({"cleanup_seconds": cleanup_seconds, "attempt_wall_seconds": attempt_wall_seconds,
                           "attempt_wall_scope": "Worker initialization, rollout, metrics and owned-resource cleanup; excludes final result persistence and separately hosted GPU service lifetime."})
            if failure_record is not None:
                result.update({"status": "error", "phase": failure_record.get("phase", "rollout"),
                               "error": failure_record["error"]})
                if cleanup_errors:
                    result["cleanup_errors"] = failure_record["cleanup_errors"]
            write_json(out/"result.json", result)
        if cleanup_errors and active_error is None:
            raise cleanup_errors[0][1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",default="configs/fixed20.json")
    p.add_argument("--dataset",default="/raid/data/episodes/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz")
    p.add_argument("--scene-root",default="/raid/data/scene_dataset")
    p.add_argument("--output",required=True)
    p.add_argument("--key-file",default="/raid/data/lu_ckpt/spatialvln/.ark_api_key")
    p.add_argument("--model",default="deepseek-v4-1-flash-260910")
    p.add_argument("--api-direct",action="store_true",
                   help="Disable proxy/certificate environment inheritance for Ark requests only")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--gpu",type=int,default=5)
    p.add_argument("--waypoint-device", default=None,
                   help="Torch device for the waypoint model; defaults to the simulator CUDA device")
    p.add_argument("--perception-port",type=int,default=18765)
    p.add_argument("--perception-ports",default=None,
                   help="Comma-separated loopback ports for replicated perception services")
    p.add_argument("--attention-backend",choices=ATTENTION_BACKENDS,
                   default=os.environ.get("SPATIALVLN_ATTENTION", "eager"),
                   help="Expected perception service backend; frozen in config.json")
    optimization_group = p.add_mutually_exclusive_group()
    optimization_group.add_argument("--inference-optimizations",action="store_true",default=None,
                                    help="Require perception generation memory optimizations")
    optimization_group.add_argument("--no-inference-optimizations",action="store_false",
                                    dest="inference_optimizations",
                                    help="Require perception generation memory optimizations disabled")
    kv_group = p.add_mutually_exclusive_group()
    kv_group.add_argument("--fixed-kv-cache",action="store_true",default=None,
                         help="Require preallocated SpatialBot KV cache, preserving full history")
    kv_group.add_argument("--no-fixed-kv-cache",action="store_false",dest="fixed_kv_cache")
    fp32_group = p.add_mutually_exclusive_group()
    fp32_group.add_argument("--fp32-k-cache", action="store_true", default=None,
                            help="Keep fixed-cache K in FP32 for original eager decode")
    fp32_group.add_argument("--no-fp32-k-cache", action="store_false", dest="fp32_k_cache")
    p.add_argument("--region-devices", help="Comma-separated auxiliary CUDA devices in perception-port order")
    p.add_argument("--perception-batch-size",type=int,default=os.environ.get("SPATIALVLN_BATCH_SIZE", "4"),
                   help="Expected service batch size; frozen in config.json")
    p.add_argument("--max-steps",type=int,default=40)
    p.add_argument("--max-actions",type=int,default=500)
    p.add_argument("--max-probe-actions",type=int,default=150,
                   help="Global primitive-action budget for all physical CSE out-and-back motions")
    p.add_argument("--max-stalled-steps",type=int,default=8,
                   help="End without STOP after this many normal moves below 5 cm displacement; 0 disables")
    p.add_argument("--controller",choices=("depth_steer","legacy"),default="depth_steer")
    p.add_argument("--seed",type=int,default=20261016)
    p.add_argument("--serial-branches",action="store_true")
    p.add_argument("--parallel-memory",action="store_true",
                   help="Update the two independent memories concurrently, then join before progress")
    p.add_argument("--staged-perception",action="store_true",
                   help="Overlap semantic filtering with final GPU door evidence; wait before memory")
    p.add_argument("--compact-filter",action="store_true",
                   help="Use full descriptions plus validated RAM deletion indices")
    p.add_argument("--sparse-filter",action="store_true",
                   help="Return validated edits to contradicted view evidence; preserve unchanged views")
    p.add_argument("--filter-workers",type=int,choices=(1,4),default=1,
                   help="Parallel filter requests; all read full context and join before memory")
    p.add_argument("--no-exploration",action="store_true")
    p.add_argument("--ablation-arm",choices=tuple(ABLATION_ARMS),default="M3",
                   help="Frozen reviewer-ablation configuration")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--import-completed-from",default=None,
                   help="Seed a fresh output with validated completions from a compatible prior run")
    p.add_argument("--api-retry-wait-seconds",type=int,default=1800,
                   help="Maximum cumulative no-progress wait for end-of-run transient API retries")
    p.add_argument("--api-retry-timeout-seconds",type=int,default=60,
                   help="Per-request read timeout while retrying API-skipped episodes")
    args=p.parse_args()
    if args.sparse_filter and (args.compact_filter or args.filter_workers != 1):
        p.error("sparse-filter requires the single-request filter and cannot be combined with compact-filter")
    if args.inference_optimizations is None:
        optimization_setting = os.environ.get("SPATIALVLN_INFERENCE_OPTIMIZATIONS", "0")
        if optimization_setting not in ("0", "1"):
            p.error("SPATIALVLN_INFERENCE_OPTIMIZATIONS must be 0 or 1")
        args.inference_optimizations = optimization_setting == "1"
    if args.fixed_kv_cache is None:
        kv_setting = os.environ.get("SPATIALVLN_FIXED_KV_CACHE", "0")
        if kv_setting not in ("0", "1"):
            p.error("SPATIALVLN_FIXED_KV_CACHE must be 0 or 1")
        args.fixed_kv_cache = kv_setting == "1"
    if args.fp32_k_cache is None:
        fp32_setting = os.environ.get("SPATIALVLN_FP32_K_CACHE", "0")
        if fp32_setting not in ("0", "1"):
            p.error("SPATIALVLN_FP32_K_CACHE must be 0 or 1")
        args.fp32_k_cache = fp32_setting == "1"
    if args.fp32_k_cache and (not args.fixed_kv_cache or args.attention_backend != "flash_prefill"):
        p.error("FP32 K cache requires fixed KV and flash_prefill")
    if args.attention_backend not in ATTENTION_BACKENDS or args.perception_batch_size < 1:
        p.error("Expected perception backend or batch size is invalid")
    if args.workers < 1 or args.max_steps < 1 or args.max_actions < 2:
        p.error("workers/max-steps must be positive; max-actions must include movement and STOP")
    if args.waypoint_device is None:
        args.waypoint_device = "cuda:%d" % args.gpu
    if re.fullmatch(r"(?:cpu|cuda:[0-9]+)", args.waypoint_device) is None:
        p.error("waypoint-device must be cpu or an explicit CUDA index")
    if args.max_probe_actions < 0 or args.max_stalled_steps < 0:
        p.error("probe/stagnation budgets cannot be negative")
    if args.api_retry_wait_seconds < 0 or args.api_retry_timeout_seconds < 1:
        p.error("API retry wait must be nonnegative and retry timeout must be positive")
    if args.resume and args.import_completed_from:
        p.error("--resume and --import-completed-from are mutually exclusive")
    config=vars(args).copy()
    config["parallel_branches"]=not args.serial_branches
    config["exploration"]=not args.no_exploration and arm_settings(args.ablation_arm)["trigger"] != "off"
    config["ablation_settings"]=arm_settings(args.ablation_arm)
    config["random_probe_probability"]=RANDOM_PROBE_PROBABILITY
    manifest=json.loads(Path(args.manifest).read_text())
    ids=[str(x) for x in manifest["episode_ids"]]
    if not ids:
        raise ValueError("Manifest must contain at least one episode")
    if len(set(ids))!=len(ids):
        raise ValueError("Manifest contains duplicate episode IDs")
    dataset_bytes=Path(args.dataset).read_bytes()
    dataset_hash=hashlib.sha256(dataset_bytes).hexdigest()
    if manifest.get("dataset_sha256")!=dataset_hash:
        raise ValueError("Dataset differs from frozen manifest")
    episodes={str(e["episode_id"]):e for e in json.loads(gzip.decompress(dataset_bytes))["episodes"]}
    if any(i not in episodes for i in ids):
        raise ValueError("Manifest contains unavailable episodes")
    gt_path=Path(args.dataset.replace(".json.gz","_gt.json.gz"))
    gt_bytes=gt_path.read_bytes()
    gt=json.loads(gzip.decompress(gt_bytes))
    if any(not gt.get(i,{}).get("locations") for i in ids):
        raise ValueError("Frozen evaluation cohort requires a reference trajectory for every episode")
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    ports=[int(v) for v in args.perception_ports.split(",")] if args.perception_ports else [args.perception_port]
    if not ports or any(not 1 <= port <= 65535 for port in ports):
        raise ValueError("Perception ports must be in 1..65535")
    region_devices = args.region_devices.split(",") if args.region_devices else []
    if region_devices and (len(region_devices) != len(ports)
                           or any(re.fullmatch(r"cuda:[0-9]+", device) is None for device in region_devices)):
        raise ValueError("Region devices must be explicit CUDA indices, one per perception port")
    config["region_devices_by_port"] = dict(zip(map(str, ports), region_devices))
    config["source_sha256"] = implementation_sha256()
    config["perception_identities"] = freeze_perception_services(config, ports, config["source_sha256"])
    public={k:v for k,v in config.items() if k not in ("key_file","resume","import_completed_from")}
    public.update({"manifest":manifest,"dataset_sha256":dataset_hash})
    public["reference_sha256"]=hashlib.sha256(gt_bytes).hexdigest()
    config_path=output/"config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=public:
        raise ValueError("Output config changed; use a fresh output directory")
    write_json(config_path,public)
    source_dir=output/"source"/"spatialvln"
    source_dir.mkdir(parents=True,exist_ok=True)
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copy2(source,source_dir/source.name)
    imported_ids = set()
    if args.import_completed_from:
        imported_ids = import_completed_results(
            args.import_completed_from, output, ids, dataset_hash, public["reference_sha256"])
    started=time.monotonic()
    results, jobs=[],[]
    for index,i in enumerate(ids):
        result_path=output/"episodes"/i/"result.json"
        if (args.resume or i in imported_ids) and result_path.exists():
            result=json.loads(result_path.read_text())
            if result.get("status")=="complete":
                validate_completed_result(result,i,require_ndtw=True)
                results.append(result)
                continue
        if result_path.exists() and not args.resume:
            raise ValueError("Existing results; use --resume or a fresh output directory")
        episode_directory=result_path.parent
        if episode_directory.exists() and any(episode_directory.iterdir()):
            if not args.resume:
                raise ValueError("Existing incomplete artifacts; use --resume or a fresh output directory")
            archive_incomplete_attempt(episode_directory)
        reference=gt.get(i,{}).get("locations")
        job_config=dict(config,perception_port=ports[index%len(ports)])
        jobs.append((job_config,episodes[i],reference))
    context=multiprocessing.get_context("spawn")
    resumed_count=len(results)
    errors=[]
    api_retry_attempts=0
    api_retry_rounds=0
    api_retry_wait_seconds=0.

    def execute_batch(pool, batch, phase):
        transient=[]
        successes=0
        futures={pool.submit(run_episode,job):job for job in batch}
        for future in as_completed(futures):
            job=futures[future]
            i=str(job[1]["episode_id"])
            try:
                result=future.result()
                results.append(result)
                successes += 1
                print(json.dumps({"episode":i,"complete":len(results),
                                  "success":result["metrics"]["success"],
                                  "seconds":result["episode_seconds"],"phase":phase}),flush=True)
            except Exception as error:
                if is_transient_api_error(error):
                    transient.append(job)
                    print(json.dumps({"episode":i,"status":"api_skipped",
                                      "phase":phase,"reason":"transient_api_unavailable"}),flush=True)
                    continue
                # No headers, API response bodies, or credential values in error output.
                import traceback
                traceback.print_exc()
                record={"episode_id":i,"error":type(error).__name__}
                errors.append(record)
                write_json(output/"episodes"/i/"error.json",record)
                print(json.dumps({"episode":i,"status":"error",
                                  "error":type(error).__name__,"phase":phase}),flush=True)
        return transient, successes

    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context) as pool:
        pending_api,_=execute_batch(pool,jobs,"initial")
        while pending_api and api_retry_wait_seconds < args.api_retry_wait_seconds:
            api_retry_rounds += 1
            # Rotate at most one worker-width group. This avoids re-enqueuing a
            # large failed cohort behind an unavailable endpoint and gives every
            # skipped episode a bounded turn at the tail of the run.
            batch,pending_api=pending_api[:args.workers],pending_api[args.workers:]
            retry_batch=[]
            for job in batch:
                episode_id=str(job[1]["episode_id"])
                archive_incomplete_attempt(output/"episodes"/episode_id)
                retry_config=dict(job[0],api_timeout=args.api_retry_timeout_seconds,api_retries=1)
                retry_batch.append((retry_config,job[1],job[2]))
            api_retry_attempts += len(retry_batch)
            retry_started=time.monotonic()
            retry_failed,retry_successes=execute_batch(pool,retry_batch,"api_retry")
            retry_elapsed=time.monotonic()-retry_started
            pending_api.extend(retry_failed)
            if retry_failed and retry_successes == 0:
                api_retry_wait_seconds += retry_elapsed
                remaining=args.api_retry_wait_seconds-api_retry_wait_seconds
                if pending_api and remaining > 0:
                    pause=min(15.,remaining)
                    print(json.dumps({"status":"api_retry_wait","seconds":pause,
                                      "pending":len(pending_api)}),flush=True)
                    time.sleep(pause)
                    api_retry_wait_seconds += pause
    skipped_api_episodes=[]
    for job in pending_api:
        episode_id=str(job[1]["episode_id"])
        record={"episode_id":episode_id,"status":"skipped",
                "reason":"transient API unavailable after bounded end-of-run retries",
                "retry_wait_limit_seconds":args.api_retry_wait_seconds}
        write_json(output/"episodes"/episode_id/"api_skip.json",record)
        skipped_api_episodes.append(episode_id)
    summary={"requested":len(ids),"completed":len(results),"errors":errors,
             "newly_executed":len(jobs),"resumed_episodes":resumed_count,
             "imported_episodes":len(imported_ids),
             "api_retry_attempts":api_retry_attempts,"api_retry_rounds":api_retry_rounds,
             "api_retry_wait_seconds":api_retry_wait_seconds,
             "api_retry_wait_limit_seconds":args.api_retry_wait_seconds,
             "api_retry_exhausted":bool(skipped_api_episodes),
             "skipped_api_episodes":skipped_api_episodes,
             "wall_seconds_this_invocation":time.monotonic()-started,
             "episode_ids":ids,"evaluation_complete":len(results)==len(ids)}
    summary["timing_definition"]={"episode_seconds":"includes worker model initialization on its first episode, perception queue, API and all motion; excludes final metric computation and resource cleanup",
                                  "attempt_wall_seconds":"includes worker initialization, rollout, metric computation and client/planner/simulator cleanup; excludes final result persistence and separately hosted GPU service lifetime",
                                  "cleanup_seconds":"owned client/planner/simulator cleanup only; cancellation does not preempt an already running service GPU request",
                                  "perception":"With staged_perception this is uncovered observation wait; total RPC overlaps filter/CWP. Stage totals are disjoint caller wall intervals.",
                                  "perception_queue":"Diagnostic service queue, nested in RPC and potentially overlapping other work; never add to phase sum.",
                                  "wall_seconds_this_invocation":"includes worker startup and final metrics; excludes separately started perception services"}
    if results:
        summary["mean_episode_seconds"]=float(np.mean([r["episode_seconds"] for r in results]))
        summary["median_episode_seconds"]=float(np.median([r["episode_seconds"] for r in results]))
        summary["p95_episode_seconds"]=float(np.percentile([r["episode_seconds"] for r in results],95))
        summary["mean_stage_seconds"]={k:float(np.mean([r["timing"][k] for r in results]))
                                       for k in results[0]["timing"]}
        key="metrics" if len(results)==len(ids) else "metrics_completed_only"
        summary[key]={k:float(np.mean([r["metrics"][k] for r in results]))
                            for k in results[0]["metrics"]}
        summary["successful_episodes"]=sum(r["metrics"]["success"] for r in results)
        summary["successes_over_requested"]=summary["successful_episodes"]/len(ids)
    write_json(output/"summary.json",summary)
    with (output/"invocations.jsonl").open("a") as ledger:
        ledger.write(json.dumps({"wall_seconds":summary["wall_seconds_this_invocation"],
                                "newly_executed":len(jobs),"resumed_episodes":resumed_count,
                                "completed_total":len(results),"errors":errors,
                                "skipped_api_episodes":skipped_api_episodes,
                                "api_retry_attempts":api_retry_attempts})+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    if errors:
        raise SystemExit(1)


if __name__=="__main__":
    main()
