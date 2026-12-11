"""Observation-only Progressive Spatial Perception (PSP).

The public boundary deliberately accepts only RGB, metric depth and an optional
observed occupancy grid. It cannot access an episode, simulator, goal, semantic
annotation, shortest path, or reference trajectory. Bearings are radians, with
positive values to the left. Sector i has bearing i * pi / 6.

RAM and SpatialBot run on batches, with deterministic, content-addressed caches.
GroundingDINO localizes semantic door candidates; measured depth (never an LLM's
guessed distance) supplies metric geometry. LLM consistency filtering and region
memory are applied by the planner after this module returns its raw evidence.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image


ASSET_ROOT = Path(os.environ.get("SPATIALVLN_ASSETS", "/raid/data/lu_ckpt/spatialvln"))
REGIONS = (("front", (1, 0, 11)), ("left", (4, 3, 2)),
           ("back", (7, 6, 5)), ("right", (10, 9, 8)))
_SPATIALBOT_LOAD_LOCK = threading.Lock()
VIEW_PROMPT = (
    "Describe this indoor view for navigation. Identify visible furniture, "
    "landmarks, colors, doorways, stairs and their left/center/right positions. "
    "If a sign is visible, quote its clearly readable text and position; call "
    "an illegible sign unreadable, never guess its text. Describe clearly visible "
    "passage openings and obstacles; leave uncertain passage states unspecified. "
    "Use the second image as depth evidence. Describe only "
    "visible evidence in at most three concise sentences; do not infer a route "
    "or unseen rooms."
)
REGION_PROMPT = (
    "Describe this indoor panoramic region. Identify its visible room type, "
    "distinctive furniture, doorways and stairs with left/center/right positions. "
    "If signs are visible, quote only clearly readable text and give their "
    "positions; call illegible signs unreadable, never guess their text. Describe "
    "clearly visible passage openings and obstacles; leave uncertain passage "
    "states unspecified. Do not infer "
    "anything behind walls. Answer in at most three concise sentences."
)
DOOR_PROMPT = (
    "Describe this doorway crop: its visible color and material, and any objects "
    "or room features actually visible through it. Do not decide traversability "
    "or infer an unseen room. Answer in at most two concise sentences."
)


def wrap_angle(angle):
    return (float(angle) + math.pi) % (2 * math.pi) - math.pi


def depth_to_rgb(depth_m):
    """SpatialBot's published lossless millimetre-to-RGB depth encoding."""
    depth = np.clip(np.nan_to_num(depth_m, nan=0.0, posinf=0.0), 0, 65.535)
    mm = np.rint(depth * 1000).astype(np.uint32)
    return Image.fromarray(np.stack(((mm // 1024) * 4, (mm // 32) * 8,
                                    (mm % 32) * 8), axis=-1).astype(np.uint8))


def regional_panoramas(rgb, hfov_degrees=90.0):
    """Join nonoverlapping 30-degree center strips, preserving left/right.

    Pasting entire 90-degree cameras triplicates objects in adjacent views. The
    perspective center crop avoids that error and produces a 90-degree region.
    """
    width = rgb.shape[2]
    fraction = math.tan(math.radians(15)) / math.tan(math.radians(hfov_degrees / 2))
    half = max(1, int(round(width * fraction / 2)))
    center = width // 2
    return [Image.fromarray(np.concatenate(
        [rgb[i, :, center-half:center+half] for i in indices], axis=1))
        for _, indices in REGIONS]


class EvidenceCache:
    """SQLite WAL allows separate episode workers to share exact observations."""
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path), timeout=60, check_same_thread=False)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("CREATE TABLE IF NOT EXISTS evidence (key TEXT PRIMARY KEY, value TEXT)")
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(namespace, images):
        h = hashlib.sha256(namespace.encode())
        for image in images:
            array = np.asarray(image)
            h.update(str((array.shape, str(array.dtype))).encode())
            h.update(array.tobytes())
        return h.hexdigest()

    def get(self, key):
        with self.lock:
            row = self.connection.execute("SELECT value FROM evidence WHERE key=?", (key,)).fetchone()
            self.hits += int(row is not None)
            self.misses += int(row is None)
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        with self.lock:
            self.connection.execute("INSERT OR REPLACE INTO evidence VALUES (?, ?)",
                                    (key, json.dumps(value, ensure_ascii=False)))
            self.connection.commit()

    def close(self):
        with self.lock:
            self.connection.close()


def _check_checkpoint(path, min_bytes):
    path = Path(path)
    if not path.exists() or path.stat().st_size < min_bytes:
        raise RuntimeError("Missing/truncated perception checkpoint: %s" % path)


def checkpoint_identity(paths):
    """Hash weights once, then retain a stat-validated digest beside each file."""
    identities = []
    for path in paths:
        path = Path(path)
        stat = path.stat()
        sidecar = path.with_name(path.name + ".sha256.json")
        cached = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        if cached.get("size") != stat.st_size or cached.get("mtime_ns") != stat.st_mtime_ns:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(16*1024*1024), b""):
                    digest.update(block)
            cached = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest.hexdigest()}
            # Checkpoints may be read-only shared files; caching their hash is optional.
            try:
                temp = sidecar.with_name(sidecar.name + ".%d.tmp" % os.getpid())
                temp.write_text(json.dumps(cached))
                temp.replace(sidecar)
            except OSError:
                pass
        identities.append(cached["sha256"])
        official = path.parent / "hf_public_checksums.json"
        if official.exists():
            entry = json.loads(official.read_text()).get("files", {}).get(path.name, {})
            expected = entry.get("lfs", {}).get("sha256")
            if expected and expected != cached["sha256"]:
                raise RuntimeError("Checkpoint differs from official public SHA256: %s" % path.name)
    return hashlib.sha256("".join(identities).encode()).hexdigest()[:20]


class SpatialBotDescriptor:
    def __init__(self, model_path=None, device="cuda:0", batch_size=2, max_new_tokens=90,
                 attention_backend=None, inference_optimizations=None, fixed_kv_cache=None,
                 fp32_k_cache=None):
        import torch
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        if inference_optimizations is None:
            setting = os.environ.get("SPATIALVLN_INFERENCE_OPTIMIZATIONS", "0")
            if setting not in ("0", "1"):
                raise ValueError("SPATIALVLN_INFERENCE_OPTIMIZATIONS must be 0 or 1")
            inference_optimizations = setting == "1"
        self.inference_optimizations = bool(inference_optimizations)
        if fixed_kv_cache is None:
            setting = os.environ.get("SPATIALVLN_FIXED_KV_CACHE", "0")
            if setting not in ("0", "1"):
                raise ValueError("SPATIALVLN_FIXED_KV_CACHE must be 0 or 1")
            fixed_kv_cache = setting == "1"
        if type(fixed_kv_cache) is not bool:
            raise TypeError("fixed_kv_cache must be a boolean")
        self.fixed_kv_cache = fixed_kv_cache
        if fp32_k_cache is None:
            setting = os.environ.get("SPATIALVLN_FP32_K_CACHE", "0")
            if setting not in ("0", "1"):
                raise ValueError("SPATIALVLN_FP32_K_CACHE must be 0 or 1")
            fp32_k_cache = setting == "1"
        if type(fp32_k_cache) is not bool:
            raise TypeError("fp32_k_cache must be a boolean")
        self.fp32_k_cache = fp32_k_cache
        self.attention_backend = attention_backend or os.environ.get("SPATIALVLN_ATTENTION", "eager")
        if self.fp32_k_cache and (not self.fixed_kv_cache or self.attention_backend != "flash_prefill"):
            raise ValueError("fp32_k_cache requires fixed_kv_cache and flash_prefill attention")
        self.path = Path(model_path or ASSET_ROOT / "models/SpatialBot-3B")
        for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            _check_checkpoint(self.path / shard, 100_000_000)
        signature = checkpoint_identity([self.path / "model-00001-of-00002.safetensors",
                                         self.path / "model-00002-of-00002.safetensors"])
        config = AutoConfig.from_pretrained(str(self.path), trust_remote_code=True, local_files_only=True)
        tower = self.path.parent / "siglip-so400m-patch14-384"
        config.mm_vision_tower = str(tower)
        config.tokenizer_padding_side = "left"
        model_class = get_class_from_dynamic_module("modeling_bunny_phi.BunnyPhiForCausalLM",
                                                   str(self.path), local_files_only=True)
        implementation = sys.modules[model_class.__module__]

        def embedded_vision_tower(vision_config, **kwargs):
            # The released merged checkpoint already contains all 421 frozen
            # vision tensors. Upstream delay_load=True drops them as unexpected
            # keys and the archived code also hard-codes its author's home path.
            # Materialize the same 26-layer architecture before checkpoint load,
            # so those exact tensors are restored, without a second model fetch.
            vision = implementation.SigLipVisionTower(config.mm_vision_tower,
                                                       vision_config, delay_load=True)
            vision.vision_tower = implementation.SigLipVisionModel(vision.config)
            del vision.vision_tower.vision_model.encoder.layers[-1:]
            vision.vision_tower.vision_model.head = torch.nn.Identity()
            vision.vision_tower.requires_grad_(False)
            vision.is_loaded = True
            return vision

        # The upstream module is shared by both model instances. Only this load
        # needs the temporary factory; generation hooks remain instance-local.
        with _SPATIALBOT_LOAD_LOCK:
            original_factory = getattr(implementation, "build_vision_tower", None)
            implementation.build_vision_tower = embedded_vision_tower
            try:
                self.model, loading = model_class.from_pretrained(
                    str(self.path), config=config, torch_dtype=torch.float16,
                    low_cpu_mem_usage=True, local_files_only=True, output_loading_info=True)
            finally:
                if original_factory is None:
                    del implementation.build_vision_tower
                else:
                    implementation.build_vision_tower = original_factory
        if loading.get("missing_keys") or loading.get("unexpected_keys") or loading.get("mismatched_keys"):
            raise RuntimeError("SpatialBot checkpoint architecture mismatch: %s" % loading)
        self.model.eval().to(device)
        self.model.get_vision_tower().load_model()
        self.model.get_vision_tower().to(device=device, dtype=torch.float16)
        if self.attention_backend == "sdpa":
            from .attention import enable_phi_sdpa
            enable_phi_sdpa(self.model)
        elif self.attention_backend in ("flash_safe", "flash_vision", "flash_prefill"):
            from .attention import enable_flash_safe
            enable_flash_safe(self.model, phi=self.attention_backend != "flash_vision",
                              prefill_only=self.attention_backend == "flash_prefill")
        elif self.attention_backend != "eager":
            raise ValueError("attention_backend must be eager, sdpa, flash_safe, flash_vision or flash_prefill")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path), trust_remote_code=True,
                                                       local_files_only=True, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.identity = "SpatialBot-3B-v2:%s:tokens%d:batch%d:%s" % (signature, self.max_new_tokens, self.batch_size, self.attention_backend)
        if self.inference_optimizations:
            self.identity += ":generation_memory_v1"
        if self.fixed_kv_cache:
            self.identity += ":fixed_kv_v1"
        if self.fp32_k_cache:
            self.identity += ":fp32_k_v1"

    def describe(self, image_sets, prompt):
        from transformers import LogitsProcessor, LogitsProcessorList
        from .attention import generation_memory_context, fixed_kv_cache_context
        torch = self.torch

        class FiniteLogits(LogitsProcessor):
            def __call__(self, input_ids, scores):
                if not torch.isfinite(scores).all().item():
                    raise RuntimeError("SpatialBot produced nonfinite logits; perception aborted")
                return scores

        result = []
        for start in range(0, len(image_sets), self.batch_size):
            group = image_sets[start:start+self.batch_size]
            rows = []
            flat_images = []
            for images in group:
                prefix = ("A chat between a curious user and an artificial intelligence assistant. "
                          "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: ")
                rows.append(self.tokenizer(prefix).input_ids + [-201-i for i in range(len(images))]
                            + self.tokenizer("\n" + prompt + " ASSISTANT:").input_ids)
                flat_images.extend(images)
            length = max(map(len, rows))
            ids = torch.full((len(rows), length), self.tokenizer.pad_token_id,
                             dtype=torch.long, device=self.device)
            mask = torch.zeros_like(ids)
            for i, row in enumerate(rows):
                ids[i, -len(row):] = torch.tensor(row, device=self.device)
                mask[i, -len(row):] = 1
            with torch.inference_mode():
                images = self.model.process_images(flat_images, self.model.config).to(
                    device=self.device, dtype=self.model.dtype)
                generation_kwargs = dict(
                    attention_mask=mask, images=images, do_sample=False,
                    max_new_tokens=self.max_new_tokens, use_cache=True,
                    logits_processor=LogitsProcessorList([FiniteLogits()]),
                    # HF repetition penalties index input IDs and cannot accept
                    # SpatialBot's negative image sentinels (-201/-202).
                    pad_token_id=self.tokenizer.pad_token_id, repetition_penalty=1.0,
                    num_beams=1, num_return_sequences=1, output_attentions=False,
                    output_hidden_states=False, return_dict_in_generate=False)
                with generation_memory_context(self.model, generation_kwargs,
                                               enabled=self.inference_optimizations):
                    with fixed_kv_cache_context(self.model, generation_kwargs, enabled=self.fixed_kv_cache,
                                                fp32_keys=self.fp32_k_cache):
                        generated = self.model.generate(ids, **generation_kwargs)
            result.extend(self.tokenizer.batch_decode(generated[:, length:], skip_special_tokens=True))
        result = [r.strip() for r in result]
        if any(not text or len(set(text)) < 3 for text in result):
            raise RuntimeError("SpatialBot returned an empty or degenerate caption; refusing to cache it")
        return result


class RAMTagger:
    def __init__(self, device="cuda:0", batch_size=4, asset_root=ASSET_ROOT):
        import torch
        sys.path.insert(0, str(Path(asset_root) / "vendor/recognize-anything"))
        from ram.models import ram
        from ram import get_transform
        checkpoint = Path(asset_root) / "models/RAM/ram_swin_large_14m.pth"
        _check_checkpoint(checkpoint, 100_000_000)
        self.model = ram(pretrained=str(checkpoint), image_size=384, vit="swin_l",
                         text_encoder_type=str(Path(asset_root) / "models/bert-base-uncased")).eval()
        # RAM's caption decoder is unused for tag inference. Shared tagging
        # parameters stay alive through tagging_head; no prediction changes.
        del self.model.text_decoder
        del self.model.tag_encoder
        self.model.to(device)
        self.transform = get_transform(image_size=384)
        self.device, self.batch_size, self.torch = device, batch_size, torch
        self.identity = "RAM-swin-large-384:" + checkpoint_identity([checkpoint])

    def tag(self, images):
        result = []
        for start in range(0, len(images), self.batch_size):
            batch = self.torch.stack([self.transform(x) for x in images[start:start+self.batch_size]]).to(self.device)
            with self.torch.inference_mode():
                english, _ = self.model.generate_tag(batch)
            result.extend([[tag.strip() for tag in tags.split(" | ") if tag.strip()] for tags in english])
        return result


class GroundingDoorDetector:
    def __init__(self, device="cuda:0", asset_root=ASSET_ROOT, threshold=0.3):
        import torch
        sys.path.insert(0, str(Path(asset_root) / "vendor/GroundingDINO"))
        from groundingdino.models import build_model
        from groundingdino.util.slconfig import SLConfig
        from groundingdino.util.misc import clean_state_dict
        import groundingdino.datasets.transforms as transforms
        import groundingdino.models.GroundingDINO.ms_deform_attn as deform
        # Upstream CUDA extension is optional for inference. Its exact PyTorch
        # implementation also works on CUDA and avoids a local compiler dependency.
        if not hasattr(deform, "_C"):
            def pure_torch_apply(value, shapes, starts, locations, weights, im2col_step):
                return deform.multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)
            deform.MultiScaleDeformableAttnFunction.apply = staticmethod(pure_torch_apply)
        config = SLConfig.fromfile(str(Path(asset_root) / "vendor/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"))
        config.device = device
        config.text_encoder_type = str(Path(asset_root) / "models/bert-base-uncased")
        checkpoint = Path(asset_root) / "models/GroundingDINO/groundingdino_swint_ogc.pth"
        _check_checkpoint(checkpoint, 100_000_000)
        self.model = build_model(config)
        state = torch.load(str(checkpoint), map_location="cpu")
        self.model.load_state_dict(clean_state_dict(state["model"]), strict=False)
        self.model.eval().to(device)
        self.transform = transforms.Compose([
            transforms.RandomResize([384], max_size=640), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.device, self.torch, self.threshold = device, torch, threshold
        self.identity = "GroundingDINO-SwinT-384:%s:threshold%s" % (checkpoint_identity([checkpoint]), threshold)

    def detect(self, images):
        results = []
        for image in images:
            tensor, _ = self.transform(image, None)
            with self.torch.inference_mode():
                output = self.model(tensor[None].to(self.device), captions=["door . doorway ."])
            confidence = output["pred_logits"].sigmoid()[0].amax(-1)
            mask = confidence > self.threshold
            boxes = output["pred_boxes"][0, mask].cpu().numpy()
            scores = confidence[mask].cpu().tolist()
            candidates = []
            for (cx, cy, width, height), score in zip(boxes, scores):
                box = [max(0.0, float(cx-width/2)), max(0.0, float(cy-height/2)),
                       min(1.0, float(cx+width/2)), min(1.0, float(cy+height/2))]
                # Very broad detections are entire walls/rooms, not localized doors.
                if width < 0.85 and height > 0.2 and width > 0.035:
                    candidates.append({"box": box, "confidence": float(score)})
            results.append(candidates)
        return results


def opening_evidence(depth, hfov_degrees=90.0, clearance_m=0.5):
    """Observed free-passage evidence from depth discontinuities, no navmesh.

    A door-sized angular run must be deeper than both flanking wall returns.
    Width is estimated at the nearer wall plane. Invalid returns cannot support
    an opening. Output is a list of per-view, angular geometric hypotheses.
    """
    openings = []
    for view, image in enumerate(depth):
        h, w = image.shape
        band = image[int(h*.37):int(h*.68)]
        valid = np.where(np.isfinite(band) & (band > 0.05), band, np.nan)
        with np.errstate(all="ignore"):
            profile = np.nanpercentile(valid, 25, axis=0)
        profile = np.nan_to_num(profile, nan=0.0)
        window = max(3, w//64)
        # Edge padding prevents artificial depth discontinuities at image borders.
        profile = np.convolve(np.pad(profile, (window//2, window-1-window//2), mode="edge"),
                              np.ones(window)/window, mode="valid")
        jumps = np.diff(profile)
        starts = np.where(jumps > .18)[0]
        ends = np.where(jumps < -.18)[0]
        # A physical edge often spans several pixels after smoothing.
        starts = starts[np.r_[True, np.diff(starts) > window]] if len(starts) else starts
        ends = ends[np.r_[True, np.diff(ends) > window]] if len(ends) else ends
        focal = (w/2) / math.tan(math.radians(hfov_degrees/2))
        for a in starts:
            if a < window*2:
                continue
            possible = ends[(ends > a + w*.035) & (ends < a+w*.7)]
            if not len(possible):
                continue
            b = int(possible[0])
            if b >= w-window*2:
                continue
            left = float(np.median(profile[max(0,a-window*2):a+1]))
            right = float(np.median(profile[b+1:min(w,b+window*2+1)]))
            wall = max(left, right)
            inside = float(np.median(profile[a+1:b+1]))
            width = (b-a) * min(left, right) / focal
            if inside > wall+.35 and inside > clearance_m and .4 <= width <= 2.5:
                bearing = wrap_angle(view*math.pi/6 - math.atan(((a+b)/2-w/2)/focal))
                openings.append({"view_index": view, "bearing": bearing,
                                 "distance": round(wall, 3), "width": round(width, 3),
                                 "free_depth": round(inside, 3), "pixel_span": [int(a), b]})
    return openings


def observed_polar_grid(depth, hfov_degrees=90.0, radial_bins=120, radial_resolution=.05):
    """Conservative 120 x 12 observed free-space grid derived from RGB-D rays.

    Horizontal sectors use center 30-degree strips. Axial depth from the
    obstacle-height band is a conservative lower bound on horizontal radial
    clearance within that strip; the nearer quintile and a 0.15 m margin are
    used. Zeros include obstacles and unseen cells, never assumed-free space.
    """
    clearance = []
    for image in depth:
        h, w = image.shape
        focal = (w/2) / math.tan(math.radians(hfov_degrees/2))
        half = max(1, int(focal * math.tan(math.radians(15))))
        strip = image[int(h*.36):int(h*.68), w//2-half:w//2+half]
        valid = strip[np.isfinite(strip) & (strip > .05)]
        clearance.append(float(np.percentile(valid, 20)) if valid.size else 0.0)
    distances = (np.arange(radial_bins, dtype=np.float32) + 1) * radial_resolution
    grid = (distances[:, None] < np.maximum(0, np.asarray(clearance)[None, :]-.15)).astype(np.uint8)
    return grid, [round(value, 3) for value in clearance]


class SpatialPerception:
    def __init__(self, device="cuda:0", batch_size=2, cache_path=None, descriptor=None,
                 tagger=None, detector=None, hfov_degrees=90.0, max_door_crops=6,
                 model_root=None, region_device=None, region_descriptor=None):
        if region_device is not None and (not isinstance(region_device, str) or not region_device.strip()):
            raise ValueError("region_device must be a nonempty device string or None")
        if region_descriptor is not None and region_device is None:
            raise ValueError("region_descriptor requires region_device")
        primary_device = str(getattr(descriptor, "device", device))
        canonical = lambda value: "cuda:0" if value == "cuda" else value
        if region_device is not None and canonical(region_device) == canonical(primary_device):
            raise ValueError("region_device must differ from the primary device")
        root = Path(model_root).parent if model_root else ASSET_ROOT
        self.descriptor = descriptor or SpatialBotDescriptor(
            model_path=Path(model_root) / "SpatialBot-3B" if model_root else None,
            device=device, batch_size=batch_size)
        self.tagger = tagger or RAMTagger(device=device, asset_root=root)
        self.detector = detector or GroundingDoorDetector(device=device, asset_root=root)
        self.region_device = region_device
        self.region_descriptor = None
        if region_device is not None:
            self.region_descriptor = region_descriptor or SpatialBotDescriptor(
                model_path=self.descriptor.path, device=region_device,
                batch_size=self.descriptor.batch_size,
                max_new_tokens=self.descriptor.max_new_tokens,
                attention_backend=self.descriptor.attention_backend,
                inference_optimizations=self.descriptor.inference_optimizations,
                fixed_kv_cache=self.descriptor.fixed_kv_cache,
                fp32_k_cache=self.descriptor.fp32_k_cache)
            if (self.region_descriptor is self.descriptor or
                    (hasattr(self.descriptor, "model") and
                     getattr(self.region_descriptor, "model", None) is self.descriptor.model)):
                raise ValueError("region and primary descriptors must own separate model instances")
            if self.region_descriptor.identity != self.descriptor.identity:
                raise ValueError("region descriptor must match primary weights and inference settings")
            if canonical(str(getattr(self.region_descriptor, "device", None))) != canonical(region_device):
                raise ValueError("region descriptor device differs from region_device")
        self.cache = EvidenceCache(cache_path or ASSET_ROOT / "cache/perception.sqlite")
        self.hfov_degrees = hfov_degrees
        self.max_door_crops = max_door_crops
        self.lock = threading.Lock()
        self._closed = False
        self._closing = threading.Event()
        self._region_pool = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="spatialvln-region")
                             if self.region_descriptor is not None else None)
        self.backend = {"descriptor": self.descriptor.identity, "tagger": self.tagger.identity,
                        "grounding": getattr(self.detector, "identity", type(self.detector).__name__),
                        "input": "RGB-D only"}
        if self.region_descriptor is not None:
            self.backend.update(region_descriptor=self.region_descriptor.identity,
                                region_device=self.region_device,
                                region_parallel_protocol="region_parallel_v1")

    def close(self):
        """Join active inference before closing the cache; safe to call twice.

        Already running GPU work cannot be interrupted safely. This therefore
        waits for the owning observe call and its auxiliary task to finish.
        Call from the service owner, never from an observe callback.
        """
        self._closing.set()
        with self.lock:
            if self._closed:
                return
            self._closed = True
            if self._region_pool is not None:
                self._region_pool.shutdown(wait=True)
            self.cache.close()

    def _cached_tags(self, images):
        keys = [self.cache.key(self.tagger.identity, [im]) for im in images]
        result = [self.cache.get(key) for key in keys]
        missing = [i for i, value in enumerate(result) if value is None]
        if missing:
            outputs = self.tagger.tag([images[i] for i in missing])
            for i, value in zip(missing, outputs):
                result[i] = value
                self.cache.put(keys[i], value)
        return result

    def _cached_descriptions(self, image_sets, prompt, descriptor=None, cache_suffix=""):
        descriptor = self.descriptor if descriptor is None else descriptor
        namespace = descriptor.identity + cache_suffix + ":" + prompt
        keys = [self.cache.key(namespace, images) for images in image_sets]
        result = [self.cache.get(key) for key in keys]
        missing = [i for i, value in enumerate(result) if value is None]
        if missing:
            outputs = descriptor.describe([image_sets[i] for i in missing], prompt)
            if len(outputs) != len(missing):
                raise RuntimeError("SpatialBot caption count differs from input count; refusing to cache it")
            for i, value in zip(missing, outputs):
                result[i] = value
                self.cache.put(keys[i], value)
        return result

    def _region_descriptions(self, regions):
        started = time.monotonic()
        result = self._cached_descriptions(
            [[im] for im in regions], REGION_PROMPT, descriptor=self.region_descriptor,
            cache_suffix=":region_parallel_v1:" + self.region_device)
        return result, time.monotonic() - started

    def _cached_detections(self, images):
        identity = getattr(self.detector, "identity", type(self.detector).__name__)
        keys = [self.cache.key(identity, [image]) for image in images]
        result = [self.cache.get(key) for key in keys]
        missing = [i for i, value in enumerate(result) if value is None]
        if missing:
            outputs = self.detector.detect([images[i] for i in missing])
            for i, value in zip(missing, outputs):
                result[i] = value
                self.cache.put(keys[i], value)
        return result

    def observe(self, rgb, depth, occupancy=None, semantics_callback=None):
        """Return JSON-compatible evidence; depth is in metres, not normalized."""
        started = time.monotonic()
        rgb = np.asarray(rgb, dtype=np.uint8)
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if rgb.ndim != 4 or rgb.shape[0] != 12 or rgb.shape[-1] != 3:
            raise ValueError("rgb must have shape [12,H,W,3]")
        if depth.shape != rgb.shape[:3]:
            raise ValueError("depth must have shape [12,H,W], in metres")
        images = [Image.fromarray(im) for im in rgb]
        regions = regional_panoramas(rgb, self.hfov_degrees)
        observed_grid, clearance = observed_polar_grid(depth, self.hfov_degrees)
        if occupancy is None:
            occupancy = observed_grid
        stages = {}
        region_parallel = None
        with self.lock:
            if self._closed or self._closing.is_set():
                raise RuntimeError("SpatialPerception is closed")
            # One worker owns one independent model. Submission precedes the
            # unchanged 16-image RAM request and the unchanged 12-view captions.
            region_future = (self._region_pool.submit(self._region_descriptions, regions)
                             if self._region_pool is not None else None)
            try:
                phase = time.monotonic()
                tags = self._cached_tags(images + regions)
                stages["tags"] = time.monotonic()-phase
                phase = time.monotonic()
                descriptions = self._cached_descriptions(
                    [[image, depth_to_rgb(d)] for image, d in zip(images, depth)], VIEW_PROMPT)
                stages["view_captions"] = time.monotonic()-phase
                phase = time.monotonic()
                if region_future is None:
                    region_descriptions = self._cached_descriptions([[im] for im in regions], REGION_PROMPT)
                else:
                    region_descriptions, worker_seconds = region_future.result()
                    region_parallel = {"device": self.region_device,
                                       "descriptor": self.region_descriptor.identity,
                                       "protocol": "region_parallel_v1",
                                       "worker_seconds": worker_seconds,
                                       "timing_note": "worker_seconds overlaps tags/view_captions; region_captions is join wait only"}
                stages["region_captions"] = time.monotonic()-phase
            except BaseException as original_error:
                # A failing main path cannot leave a model generation/cache
                # write running into the next observation or cache shutdown.
                if region_future is not None:
                    region_future.cancel()
                    try:
                        region_future.result()
                    except BaseException as region_error:
                        if region_error is not original_error:
                            original_error.region_worker_error_type = type(region_error).__name__
                raise
            geometric = opening_evidence(depth, self.hfov_degrees)
            views = [{"view_index": i, "bearing": wrap_angle(i*math.pi/6),
                      "region": REGIONS[((i+1)//3) % 4][0],
                      "tags": tags[i], "description": descriptions[i]}
                     for i in range(12)]
            region_evidence = [{"region": name, "view_indices": list(indices),
                                "bearing": wrap_angle(j*math.pi/2),
                                "tags": tags[12+j], "description": region_descriptions[j]}
                               for j, (name, indices) in enumerate(REGIONS)]
            semantic_ready = time.monotonic()-started
            if semantics_callback is not None:
                # E_filt reads only these semantics. Door detection/captions may
                # continue on this GPU while the client runs E_filt remotely.
                # No memory/progress/action can use this incomplete message.
                semantics_callback({"views": views, "regions": region_evidence})
            phase = time.monotonic()
            doors = self._doors(images, depth, tags[:12], geometric, occupancy)
            stages["doors"] = time.monotonic()-phase
        result = {"views": views, "regions": region_evidence, "doors": doors,
                "geometric_openings": geometric,
                "occupancy": {"shape": [120, 12], "radial_resolution_m": .05,
                              "clearance_m": clearance, "source": "observed_depth_only"},
                "perception": {"descriptor": self.descriptor.identity,
                               "tagger": self.tagger.identity,
                               "seconds": round(time.monotonic()-started, 3),
                               "stage_seconds": stages,
                               "semantic_ready_seconds": semantic_ready,
                               "cache_hits": self.cache.hits, "cache_misses": self.cache.misses}}
        if region_parallel is not None:
            result["perception"]["region_parallel"] = region_parallel
        return result

    def _doors(self, images, depth, tags, geometric, occupancy):
        selected = [i for i, labels in enumerate(tags)
                    if any("door" in label.lower() or "entrance" in label.lower() for label in labels)]
        detections = self._cached_detections([images[i] for i in selected]) if selected else []
        candidates = []
        h, w = depth.shape[1:]
        focal = (w/2) / math.tan(math.radians(self.hfov_degrees/2))
        for view, boxes in zip(selected, detections):
            for detection in boxes:
                x1, y1, x2, y2 = detection["box"]
                center = (x1+x2)*w/2
                bearing = wrap_angle(view*math.pi/6-math.atan((center-w/2)/focal))
                crop_depth = depth[view, max(0,int(y1*h)):min(h,int(y2*h)),
                                   max(0,int(x1*w)):min(w,int(x2*w))]
                valid = crop_depth[np.isfinite(crop_depth) & (crop_depth > .05)]
                # Habitat depth is optical-axis distance. Convert the robust
                # door-crop estimate to horizontal range at its center bearing.
                distance = (float(np.percentile(valid, 20)) * math.sqrt(1+((center-w/2)/focal)**2)
                            if valid.size else None)
                matching = [g for g in geometric if abs(wrap_angle(g["bearing"]-bearing)) < math.radians(20)]
                # Optional 120x12 observed polar grid, where 1 denotes free space.
                # It can veto a geometric hypothesis; it cannot create a doorway.
                if occupancy is not None and matching:
                    grid = np.asarray(occupancy)
                    sector = int(round(bearing/(math.pi/6))) % 12
                    if grid.ndim != 2 or grid.shape[1] != 12:
                        raise ValueError("occupancy must be radial x 12; 1 means observed free")
                    if not np.all(grid[:min(5,len(grid)), sector] > 0):
                        matching = []
                candidates.append({"view_index": view, "bearing": bearing,
                                   "distance": round(distance, 3) if distance is not None else None,
                                   "box": detection["box"], "confidence": detection["confidence"],
                                   "state": "open" if matching else "unknown",
                                   "state_reason": "semantic_and_geometric_match" if matching else "traversability_unverified",
                                   "geometry_verified": bool(matching)})
        # Circular suppression merges the same doorway in overlapping cameras.
        merged = []
        for candidate in sorted(candidates, key=lambda d: -d["confidence"]):
            duplicate = any(abs(wrap_angle(candidate["bearing"]-other["bearing"])) < math.radians(12)
                            and (candidate["distance"] is None or other["distance"] is None or
                                 abs(candidate["distance"]-other["distance"]) < 1.0)
                            for other in merged)
            if not duplicate:
                merged.append(candidate)
        crops = []
        retained = merged[:self.max_door_crops]
        for door in retained:
            x1, y1, x2, y2 = door["box"]
            pad = .06
            box = (max(0,int((x1-pad)*w)), max(0,int((y1-pad)*h)),
                   min(w,int((x2+pad)*w)), min(h,int((y2+pad)*h)))
            d = depth[door["view_index"], box[1]:box[3], box[0]:box[2]]
            crops.append([images[door["view_index"]].crop(box), depth_to_rgb(d)])
        descriptions = self._cached_descriptions(crops, DOOR_PROMPT) if crops else []
        for door, description in zip(retained, descriptions):
            door["appearance"] = description
            door["connected_region_evidence"] = description if door["geometry_verified"] else ""
        for door in merged[self.max_door_crops:]:
            door["appearance"] = ""
            door["connected_region_evidence"] = ""
        return merged
