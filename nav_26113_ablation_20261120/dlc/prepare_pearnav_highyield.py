"""Freeze the minimum new rollouts for the reviewer tables.

The M1 job contains only the 13 official Open-Nav IDs still missing from the
fixed 30-episode mechanism cohort. Completed prior episodes remain untouched.
"""
import hashlib
import json
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT.parent / "SpatialVLN_original_v8_20261102"
RESULTS = ROOT / "eval_results"
OFFICIAL = SOURCE / "datasets/opennav100/official100_manifest.json"
DATASET = SOURCE / "datasets/opennav100/OpenNav_R2R-CE_100_bertidx.json.gz"
MECHANISM = ROOT / "manifests/mechanism30.json"
MISSING13 = ROOT / "manifests/pearnav_m1_missing13.json"
PLAN = ROOT / "manifests/pearnav_highyield_plan.json"

PRIOR = {
    "M0": RESULTS / "core400_M0_qwen37max_8ppu_dlc4bav4b2trmvm4_20261120T025619Z",
    "M1": RESULTS / "core400_M1_qwen37max_8ppu_dlc4bav4b2trmvm4_20261120T025619Z",
    "S1": RESULTS / "mechanism210_S1_qwen37max_8ppu_dlc4va1vve0h75x4_20261120T025620Z",
    "S2": RESULTS / "mechanism210_S2_qwen37max_8ppu_dlc4va1vve0h75x4_20261120T025620Z",
    "S3": RESULTS / "mechanism210_S3_qwen37max_8ppu_dlc4va1vve0h75x4_20261120T025620Z",
    "E1": RESULTS / "mechanism210_E1_qwen37max_8ppu_dlc4va1vve0h75x4_20261120T025620Z",
    "E2_failed": RESULTS / "mechanism210_E2_qwen37max_8ppu_dlc4va1vve0h75x4_20261120T025620Z",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_sha256():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "code_galbot/spatialvln").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def completed_ids(directory, arm, source_hash):
    config = json.loads((directory / "config.json").read_text())
    assert config["ablation_arm"] == arm and config["model"] == "qwen3.7-max"
    assert config["source_sha256"] == source_hash
    ids = set()
    for path in directory.glob("episodes/*/result.json"):
        result = json.loads(path.read_text())
        assert result.get("status") == "complete" and str(result.get("episode_id")) == path.parent.name
        ids.add(path.parent.name)
    return ids


def write_frozen(path, value):
    serialized = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        assert path.read_text() == serialized, "Frozen plan differs: " + str(path)
    else:
        path.write_text(serialized)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-fresh-task", choices=("core143", "policy90"))
    args = parser.parse_args()
    official = json.loads(OFFICIAL.read_text())
    mechanism = json.loads(MECHANISM.read_text())
    official_ids = [str(value) for value in official["episode_ids"]]
    mechanism_ids = [str(value) for value in mechanism["episode_ids"]]
    assert len(official_ids) == len(set(official_ids)) == 100
    assert len(mechanism_ids) == len(set(mechanism_ids)) == 30
    assert set(mechanism_ids) <= set(official_ids)
    assert sha256(DATASET) == official["dataset_sha256"] == mechanism["dataset_sha256"]

    source_hash = implementation_sha256()
    m0 = completed_ids(PRIOR["M0"], "M0", source_hash)
    m1 = completed_ids(PRIOR["M1"], "M1", source_hash)
    assert m0 == set(official_ids)
    assert m1 <= set(official_ids) and len(m1) == 68
    for arm in ("S1", "S2", "S3", "E1"):
        assert completed_ids(PRIOR[arm], arm, source_hash) == set(mechanism_ids)
    assert not list(PRIOR["E2_failed"].glob("episodes/*/result.json"))
    if args.check_fresh_task:
        assert not any(RESULTS.glob("pearnav_%s_*" % args.check_fresh_task)), (
            "Existing published pearnav task output; refresh the plan before resubmission")

    prior_m1_subset = [episode_id for episode_id in mechanism_ids if episode_id in m1]
    missing = [episode_id for episode_id in mechanism_ids if episode_id not in m1]
    assert len(prior_m1_subset) == 17 and len(missing) == 13
    assert set(prior_m1_subset).isdisjoint(missing)
    ids_hash = hashlib.sha256(("\n".join(missing) + "\n").encode()).hexdigest()
    manifest = {
        "dataset": "Open-Nav official R2R-CE 100: missing M1 IDs within frozen mechanism30",
        "dataset_sha256": official["dataset_sha256"],
        "reference_sha256": official["reference_sha256"],
        "episode_ids": missing,
        "episode_ids_sha256": ids_hash,
        "selection": "fixed mechanism30 minus validated prior M1 completions; original mechanism order",
        "mechanism_manifest_sha256": sha256(MECHANISM),
        "prior_m1_config_sha256": sha256(PRIOR["M1"] / "config.json"),
    }
    plan = {
        "model": "qwen3.7-max",
        "source_sha256": source_hash,
        "official100_manifest_sha256": sha256(OFFICIAL),
        "mechanism30_manifest_sha256": sha256(MECHANISM),
        "core143": {"M3": 100, "M1_missing": 13, "M2": 30},
        "policy90": {"E2": 30, "E3": 30, "E4": 30},
        "m1_prior_completed_subset_ids": prior_m1_subset,
        "m1_missing_ids": missing,
        "new_rollout_count": 233,
        "prior_result_directories": {name: str(path) for name, path in PRIOR.items()},
    }
    write_frozen(MISSING13, manifest)
    write_frozen(PLAN, plan)
    print(json.dumps({"official100": 100, "mechanism30": 30,
                      "prior_m1_subset": len(prior_m1_subset),
                      "m1_missing": len(missing), "new_rollouts": 233,
                      "source_sha256": source_hash}))


if __name__ == "__main__":
    main()
