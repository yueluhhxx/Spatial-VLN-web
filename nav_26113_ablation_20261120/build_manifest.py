"""Create the frozen, scene-stratified 30-episode mechanism cohort."""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "SpatialVLN_original_v8_20261102"
OFFICIAL = SOURCE / "datasets/opennav100/official100_manifest.json"
DATASET = SOURCE / "datasets/opennav100/OpenNav_R2R-CE_100_bertidx.json.gz"
OUTPUT = HERE / "manifests/mechanism30.json"


def main():
    official = json.loads(OFFICIAL.read_text())
    ids = [str(value) for value in official["episode_ids"]]
    assert len(ids) == len(set(ids)) == 100
    assert hashlib.sha256(DATASET.read_bytes()).hexdigest() == official["dataset_sha256"]
    data = json.loads(gzip.decompress(DATASET.read_bytes()))
    scenes = {str(row["episode_id"]): row["scene_id"] for row in data["episodes"]}
    counts = Counter(scenes[i] for i in ids)
    floors = {scene: count * 30 // 100 for scene, count in counts.items()}
    remainder = 30 - sum(floors.values())
    ranked = sorted(counts, key=lambda scene: (-(counts[scene] * 30 % 100), scene))
    quotas = dict(floors)
    for scene in ranked[:remainder]:
        quotas[scene] += 1
    for scene in sorted(counts):
        if quotas[scene] == 0:
            donor = max((name for name in counts if quotas[name] > 1),
                        key=lambda name: (quotas[name], counts[name], name))
            quotas[donor] -= 1
            quotas[scene] = 1
    by_scene = defaultdict(list)
    for episode_id in ids:
        by_scene[scenes[episode_id]].append(episode_id)
    selected = set()
    for scene, members in by_scene.items():
        members.sort(key=lambda episode_id: hashlib.sha256(
            ("nav-26113-mechanism30-v1:" + episode_id).encode()).hexdigest())
        selected.update(members[:quotas[scene]])
    ordered = [episode_id for episode_id in ids if episode_id in selected]
    assert len(ordered) == len(set(ordered)) == 30
    manifest = {
        "dataset": "Open-Nav official R2R-CE 100, frozen scene-stratified mechanism subset",
        "dataset_sha256": official["dataset_sha256"],
        "reference_sha256": official["reference_sha256"],
        "source_manifest_sha256": hashlib.sha256(OFFICIAL.read_bytes()).hexdigest(),
        "selection": "Hamilton scene quotas; SHA256 rank within scene; preserve official episode order",
        "selection_key": "nav-26113-mechanism30-v1",
        "scene_quotas": quotas,
        "episode_ids": ordered,
        "episode_ids_sha256": hashlib.sha256(("\n".join(ordered) + "\n").encode()).hexdigest(),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        assert json.loads(OUTPUT.read_text()) == manifest, "Frozen mechanism manifest changed"
    else:
        OUTPUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"episode_count": len(ordered), "scene_quotas": quotas}))


if __name__ == "__main__":
    main()
