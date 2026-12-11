"""Validate and submit the two frozen PearNav high-yield DLC jobs once."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
SOURCE = EXP.parent / "SpatialVLN_original_v8_20261102"
SECRET = Path("/mnt/home/yuelu/.secrets/pearnav_yuelu_api_key")
LAUNCHER = ROOT / "run_pearnav_highyield_ppu.sh"
MODEL = "qwen3.7-max"
TASKS = {"core143": {"M3": 100, "M1": 13, "M2": 30},
         "policy90": {"E2": 30, "E3": 30, "E4": 30}}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prior_api_module():
    path = SOURCE / "dlc/submit_qwen37max_extra200_ppu.py"
    spec = importlib.util.spec_from_file_location("nav26113_prior_submit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_local():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    subprocess.run(["bash", "-n", str(EXP / "run_galbot_eval.sh")], check=True)
    python = "/mnt/home/yuelu/miniforge3/envs/habitat/bin/python"
    clean_env = {key: value for key, value in os.environ.items()
                 if key not in {"PYTHONPATH", "PYTHONHOME"}}
    subprocess.run([python, "-m", "py_compile",
                    str(EXP / "code_galbot/spatialvln/runner.py"),
                    str(EXP / "code_galbot/spatialvln/planner.py"),
                    str(ROOT / "prepare_pearnav_highyield.py")], check=True,
                   env=clean_env)
    subprocess.run([python, str(EXP / "build_manifest.py")], check=True,
                   capture_output=True, text=True, env=clean_env)
    for task in TASKS:
        subprocess.run([python, str(ROOT / "prepare_pearnav_highyield.py"),
                        "--check-fresh-task", task], check=True,
                       capture_output=True, text=True, env=clean_env)
    assert stat.S_IMODE(SECRET.stat().st_mode) == 0o600
    assert 20 <= SECRET.stat().st_size <= 200
    official = json.loads((SOURCE / "datasets/opennav100/official100_manifest.json").read_text())
    mechanism = json.loads((EXP / "manifests/mechanism30.json").read_text())
    assert len(official["episode_ids"]) == 100
    assert len(mechanism["episode_ids"]) == 30
    assert set(mechanism["episode_ids"]) <= set(official["episode_ids"])
    missing = json.loads((EXP / "manifests/pearnav_m1_missing13.json").read_text())
    plan = json.loads((EXP / "manifests/pearnav_highyield_plan.json").read_text())
    assert missing["episode_ids"] == plan["m1_missing_ids"]
    assert len(missing["episode_ids"]) == 13
    assert set(missing["episode_ids"]) <= set(mechanism["episode_ids"])
    assert sum(sum(arms.values()) for arms in TASKS.values()) == plan["new_rollout_count"] == 233
    assert len(mechanism["scene_quotas"]) == 10
    assert all(value >= 1 for value in mechanism["scene_quotas"].values())
    assert sum(mechanism["scene_quotas"].values()) == 30
    assert sha256(SOURCE / "datasets/opennav100/OpenNav_R2R-CE_100_bertidx.json.gz") == official["dataset_sha256"]
    source_hash = hashlib.sha256()
    for path in sorted((EXP / "code_galbot/spatialvln").glob("*.py")):
        source_hash.update(path.name.encode())
        source_hash.update(path.read_bytes())
    assert source_hash.hexdigest() == plan["source_sha256"]
    jobs = {}
    for task, arms in TASKS.items():
        job_path = ROOT / ("job_pearnav_" + task + ".json")
        job = json.loads(job_path.read_text())
        assert job["DisplayName"] == "pearnav-26113-" + task
        assert job["WorkspaceId"] == "446451"
        assert job["ResourceId"] == "quota119rhfus0k9"
        assert job["UserCommand"] == "bash " + str(LAUNCHER) + " " + task
        assert job["JobSpecs"][0]["PodCount"] == 1
        assert job["JobSpecs"][0]["ResourceConfig"]["GPU"] == "8"
        assert job["JobSpecs"][0]["ResourceConfig"]["CPU"] == "80"
        assert job["JobMaxRunningTimeMinutes"] >= 2880
        assert all("key" not in key.lower() for key in job.get("Envs", {}))
        assert len(arms) == 3
        assert SECRET.read_bytes().strip() not in job_path.read_bytes()
        assert SECRET.read_bytes().strip() not in LAUNCHER.read_bytes()
        jobs[task] = (job_path, job)
    return jobs, source_hash.hexdigest(), sha256(EXP / "manifests/mechanism30.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    jobs, source_hash, mechanism_hash = validate_local()
    api_module = prior_api_module()
    api_module.SECRET_PATH = SECRET
    active = api_module.list_all_jobs(WorkspaceId="446451", ResourceId="quota119rhfus0k9",
                                      StartTime="2026-10-20T00:00:00Z", ShowOwn="false")
    consuming_ppu = sum(int(job.get("RequestGPU") or 0) for job in active
                        if job.get("Status") in api_module.RESOURCE_CONSUMING_STATUSES)
    queued_ppu = sum(int(job.get("RequestGPU") or 0) for job in active
                     if job.get("Status") in {"Queuing", "Bidding"})
    preflight = api_module.gateway_preflight()
    validation = {"checked_utc": datetime.now(timezone.utc).isoformat(),
                  "model": MODEL, "local_source_sha256": source_hash,
                  "mechanism_manifest_sha256": mechanism_hash,
                  "launcher_sha256": sha256(LAUNCHER),
                  "gateway_preflight": preflight,
                  "resource_consuming_ppu": consuming_ppu,
                  "resource_queued_ppu": queued_ppu,
                  "requested_ppu_per_job": 8,
                  "new_rollouts": 233,
                  "local_full_perception_smoke": "unavailable: Habitat Python has CPU-only torch"}
    if args.validate_only:
        print(json.dumps(validation, indent=2))
        return
    for task, (job_path, job) in jobs.items():
        record_path = ROOT / ("submission_pearnav_" + task + ".json")
        if record_path.exists():
            print(json.dumps({"task": task, "already_recorded": True,
                              "record": str(record_path)}), flush=True)
            continue
        listed = api_module.api("ListJobs", WorkspaceId=job["WorkspaceId"],
                                DisplayName=job["DisplayName"], PageSize=100)
        exact = [item for item in listed.get("Jobs", [])
                 if item.get("DisplayName") == job["DisplayName"]]
        if exact:
            raise RuntimeError("Job name already exists: " + job["DisplayName"])
        result = api_module.api("CreateJob", body=job)
        record = {"task": task, "job_spec_sha256": sha256(job_path),
                  "submission": result, "validation": validation}
        with record_path.open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
        print(json.dumps({"task": task, "submission": result,
                          "record": str(record_path)}), flush=True)


if __name__ == "__main__":
    main()
