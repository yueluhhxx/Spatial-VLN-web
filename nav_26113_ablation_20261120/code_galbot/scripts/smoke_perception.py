#!/usr/bin/env python3
"""Run real PSP inference on an RGB-D NPZ, without any navigation annotations."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from spatialvln.perception import SpatialPerception, VIEW_PROMPT, depth_to_rgb
from spatialvln.attention import disable_phi_sdpa, enable_phi_sdpa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="/raid/data/lu_ckpt/spatialvln/smoke/rgbd.npz")
    parser.add_argument("--output-dir", type=Path, default=Path("/raid/data/lu_ckpt/spatialvln/smoke/perception"))
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--benchmark-kernels", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with np.load(args.input, allow_pickle=False) as archive:
        rgb, depth = archive["rgb"], archive["depth"]
    start = time.monotonic()
    model = SpatialPerception(device=args.device, batch_size=args.batch_size,
                              cache_path=args.output_dir/"cache.sqlite")
    timings = {"load_seconds": time.monotonic()-start}
    print("Perception models loaded", timings, flush=True)
    start = time.monotonic()
    evidence = model.observe(rgb, depth)
    timings["first_observation_seconds"] = time.monotonic()-start
    (args.output_dir/"evidence.json").write_text(json.dumps(evidence, indent=2))
    print("First observation", timings["first_observation_seconds"], flush=True)
    start = time.monotonic()
    model.observe(rgb, depth)
    timings["exact_cache_replay_seconds"] = time.monotonic()-start
    if args.benchmark_kernels:
        image_sets = [[Image.fromarray(rgb[i]), depth_to_rgb(depth[i])] for i in (0, 3, 6, 9)]
        comparisons = {}
        for mode, batch in (("eager", 1), ("eager", 4), ("sdpa", 1), ("sdpa", 4)):
            (enable_phi_sdpa if mode == "sdpa" else disable_phi_sdpa)(model.descriptor.model)
            model.descriptor.batch_size = batch
            start = time.monotonic()
            outputs = model.descriptor.describe(image_sets, VIEW_PROMPT)
            torch.cuda.synchronize(args.device)
            comparisons["%s_batch%d" % (mode, batch)] = {
                "seconds": time.monotonic()-start, "captions": outputs}
        (args.output_dir/"kernel_comparison.json").write_text(json.dumps(comparisons, indent=2))
        timings["caption_benchmark"] = {key: value["seconds"] for key, value in comparisons.items()}
    timings["peak_gpu_allocated_gb"] = torch.cuda.max_memory_allocated(args.device)/1e9
    timings["backend"] = model.backend
    (args.output_dir/"timings.json").write_text(json.dumps(timings, indent=2))
    print(json.dumps(timings, indent=2), flush=True)


if __name__ == "__main__":
    main()
