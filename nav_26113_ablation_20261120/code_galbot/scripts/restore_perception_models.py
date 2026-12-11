#!/usr/bin/env python3
"""Restore original PSP checkpoints from their public author distributions.

Large files stay under --assets. Downloads use one connection and resumable byte
ranges, validate response lengths, and honor WiseModel's one-minute rate limit.
This script neither reads nor sends application/API credentials. SpatialBot's
HF distribution is gated; the author's README links the public WiseModel mirror.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

import requests


def download(session, url, destination, expected_size):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == expected_size:
        return
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(20):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == expected_size:
            partial.replace(destination)
            return
        headers = {"Range": "bytes=%d-" % offset} if offset else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                if response.status_code == 429:
                    print("Server rate limit: waiting 60 seconds", flush=True)
                    time.sleep(60)
                    continue
                response.raise_for_status()
                if offset:
                    if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith("bytes %d-" % offset):
                        raise RuntimeError("Server did not honor resume range")
                with partial.open("ab" if offset else "wb") as stream:
                    for block in response.iter_content(8*1024*1024):
                        stream.write(block)
            if partial.stat().st_size != expected_size:
                raise RuntimeError("Unexpected checkpoint size")
        except requests.RequestException as error:
            print("Retrying %s after %s" % (destination.name, type(error).__name__), flush=True)
            time.sleep(60)
            continue
        partial.replace(destination)
        return
    raise RuntimeError("Failed to restore %s" % destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("/raid/data/lu_ckpt/spatialvln"))
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--direct", action="store_true", help="Use a direct network connection without proxy environment variables")
    args = parser.parse_args()
    archive = args.archive or args.assets / "archive_assets/SpatialBot3B"
    models = args.assets / "models"
    destination = models / "SpatialBot-3B"
    destination.mkdir(parents=True, exist_ok=True)
    for source in archive.iterdir():
        if source.is_file() and source.suffix in (".json", ".txt", ".py"):
            target = destination / source.name
            if not target.exists():
                shutil.copy2(source, target)
    required = ["config.json", "configuration_bunny_phi.py", "modeling_bunny_phi.py",
                "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"]
    for name in required:
        if not (destination/name).is_file():
            raise RuntimeError("Original archive configuration missing: %s" % name)
    mirror = "https://download.wisemodel.cn/file-proxy/RussellRobin/SpatialBot-3B/-/raw/main/"
    files = [
        (mirror + "model-00001-of-00002.safetensors", destination / "model-00001-of-00002.safetensors", 4990950824),
        (mirror + "model-00002-of-00002.safetensors", destination / "model-00002-of-00002.safetensors", 1373673760),
        ("https://huggingface.co/xinyu1205/recognize_anything_model/resolve/main/ram_swin_large_14m.pth", models / "RAM/ram_swin_large_14m.pth", 5625634877),
        ("https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth", models / "GroundingDINO/groundingdino_swint_ogc.pth", 693997677),
    ]
    with requests.Session() as session:
        session.trust_env = not args.direct
        for url, path, size in files:
            print("Restoring", path.name, flush=True)
            download(session, url, path, size)
    # Public LFS checksums from RussRobin/SpatialBot-3B revision
    # 41d3b52c642058dfb087885bec0b8e37e0e67f8d; the runtime verifies these.
    hashes = {"model-00001-of-00002.safetensors": "7d8918a8609afb922081ff0ffda06cce13c91492e75041518bc910dc1ef73d5e",
              "model-00002-of-00002.safetensors": "3b6df6756ba8e19e11ab016ebed9a1e0bdc86771539400e38af78dcb2cef516d"}
    (destination/"hf_public_checksums.json").write_text(json.dumps({"files": {
        name: {"lfs": {"sha256": value}} for name, value in hashes.items()}}, indent=2))
    vendors = {"recognize-anything": ("https://github.com/xinyu1205/recognize-anything.git", "7cb804a8609e9f4b1a50b7f31436d2df40bb9481"),
               "GroundingDINO": ("https://github.com/IDEA-Research/GroundingDINO.git", "856dde20aee659246248e20734ef9ba5214f5e44")}
    for name, (url, revision) in vendors.items():
        target = args.assets / "vendor" / name
        if not target.exists():
            subprocess.check_call(["git", "clone", url, str(target)])
            subprocess.check_call(["git", "-C", str(target), "checkout", revision])
    print("Weights restored. Provide a complete bert-base-uncased directory at", models,
          "(SpatialBot's merged shards already include its SigLIP weights).", flush=True)


if __name__ == "__main__":
    main()
