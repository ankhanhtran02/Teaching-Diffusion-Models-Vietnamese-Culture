"""CLIP embeddings of images and texts, with the image embeddings cached by file content.

The dedupe and filter steps both need CLIP image embeddings, the split step needs them to
group related images, and Phase 6 needs them again for the memorization check. Each image
is embedded once, keyed by the sha256 of its file, and kept in
``data/cache/clip/<model>.npz``. A step whose images are all cached never loads the model.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from vncult.data.util import Progress, load_rgb
from vncult.resources import GB, is_cuda, retry_on_oom, wait_for_gpu

SAVE_EVERY = 256  # images between cache saves, so an interrupted run loses little
CLIP_GPU_NEED = 3 * GB  # ViT-L/14 in fp16 (0.9 GB) plus a batch of 16
CLIP_HEADROOM = 2 * GB


def slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model_id)


class ClipEmbedder:
    def __init__(self, model_id: str, cache_dir: str | Path, device: str = "auto",
                 batch_size: int = 16):
        self.model_id, self.device_name, self.batch_size = model_id, device, batch_size
        self.cache_path = Path(cache_dir) / "clip" / f"{slug(model_id)}.npz"
        self.cache: dict[str, np.ndarray] = {}
        if self.cache_path.exists():
            with np.load(self.cache_path) as data:
                self.cache = dict(zip(data["keys"].tolist(), data["emb"]))
        self.model = None

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        from vncult.sdxl import resolve_device

        self.device = resolve_device(self.device_name)
        dtype = torch.float16 if is_cuda(self.device) else torch.float32
        wait_for_gpu(CLIP_GPU_NEED, f"CLIP ({self.model_id})", self.device)
        self.model = CLIPModel.from_pretrained(self.model_id, dtype=dtype).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.dtype = dtype

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp.npz")
        keys = sorted(self.cache)
        with open(tmp, "wb") as f:
            np.savez(f, keys=np.array(keys), emb=np.stack([self.cache[k] for k in keys]))
        os.replace(tmp, self.cache_path)

    def images(self, keys: Sequence[str], paths: Sequence[Path], label: str = "clip") -> np.ndarray:
        """L2-normalized embeddings, one row per key; only uncached images are embedded."""
        import torch

        todo = list({k: p for k, p in zip(keys, paths) if k not in self.cache}.items())
        if todo:
            self._load()
            progress = Progress(f"{label}:clip-embed", len(todo))
            for i in range(0, len(todo), self.batch_size):
                batch = todo[i : i + self.batch_size]
                images = [load_rgb(p, max_side=448) for _, p in batch]
                inputs = self.processor(images=images, return_tensors="pt")

                def embed(pixels=inputs["pixel_values"]):
                    with torch.inference_mode():
                        feats = _features(self.model.get_image_features(
                            pixel_values=pixels.to(self.device, self.dtype)))
                    return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()

                feats = retry_on_oom(embed, what=f"{label}: CLIP batch", device=self.device,
                                     headroom=CLIP_HEADROOM)
                for (k, _), v in zip(batch, feats):
                    self.cache[k] = v.astype(np.float32)
                if (i // self.batch_size + 1) % max(1, SAVE_EVERY // self.batch_size) == 0:
                    self._save()
                progress.update(len(batch))
            self._save()
        if not keys:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([self.cache[k] for k in keys])

    def texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        self._load()
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True,
                                truncation=True).to(self.device)
        with torch.inference_mode():
            feats = _features(self.model.get_text_features(**inputs))
        return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()

    @property
    def logit_scale(self) -> float:
        self._load()
        return float(self.model.logit_scale.detach().exp())


def _features(out):
    """transformers 5 returns an output object (projected features in pooler_output);
    earlier versions return the tensor itself."""
    return out if hasattr(out, "dim") else out.pooler_output
