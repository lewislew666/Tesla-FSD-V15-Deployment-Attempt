"""Render both views from synchronized ring RGB with the published DINOv3 head."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from encode import SharedVision
from PIL import Image
from torch.nn import functional as F
from train import CLIP, RingFlow


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clip", "checkpoint", "meta-repo", "head", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--benchmark", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(993)
    encoder = (
        SharedVision.from_checkpoint(str(a.checkpoint), meta_repo=a.meta_repo)
        .eval()
        .to(a.device)
    )
    model = RingFlow(encoder.encoder.config.hidden_size).eval().to(a.device)
    model.load_state_dict(torch.load(a.head, weights_only=True, map_location="cpu"))
    with np.load(a.clip) as pack:
        rgb = torch.from_numpy(pack["ring"]).permute(0, 1, 4, 2, 3)
        stamps = pack["timestamps"][:, 0]
    if len(rgb) < CLIP or rgb.shape[1:] != (7, 3, 96, 160):
        raise ValueError(
            "Expected at least four synchronized RGB frames from seven cameras"
        )
    a.out.mkdir(parents=True, exist_ok=True)

    def predict(chunk):
        inputs = chunk.to(a.device).float().div_(255)
        features = (
            encoder.patch_grid(inputs.flatten(0, 1))
            .half()
            .float()
            .unflatten(0, (CLIP, 7))
        )
        cond = model.condition(features)
        views = model.generate(torch.randn_like(cond), cond)
        return F.interpolate(
            views, size=(160, 160), mode="bilinear", align_corners=False
        ).unflatten(0, (CLIP, 2))

    frames = []
    for start in range(0, len(rgb), CLIP):
        end = min(start + CLIP, len(rgb))
        views = predict(rgb[end - CLIP : end])[start - (end - CLIP) :]
        for pair in views:
            side_by_side = torch.cat(tuple(pair), dim=-1).permute(1, 2, 0)
            frames.append(
                Image.fromarray((255 * side_by_side).round().byte().cpu().numpy())
            )
    offsets = np.rint((stamps - stamps[0]) / 1e6).astype(int)
    durations = np.diff(offsets).tolist()
    frames[0].save(
        a.out / "views.webp",
        save_all=True,
        append_images=frames[1:],
        duration=durations + [durations[-1]],
        loop=0,
        quality=90,
    )
    if a.benchmark:
        chunk = rgb[:CLIP]

        def sync():
            if a.device == "cuda":
                torch.cuda.synchronize()

        for _ in range(10):
            predict(chunk)
        sync()
        samples = []
        for _ in range(50):
            start = time.perf_counter()
            predict(chunk)
            sync()
            samples.append(1000 * (time.perf_counter() - start))
        metrics = {
            "device": torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
            "torch": str(torch.__version__),
            "warmups": 10,
            "repeats": len(samples),
            "chunk_frames": CLIP,
            "views_per_frame": 2,
            "cameras": 7,
            "median_ms_per_chunk": float(np.median(samples)),
            "p95_ms_per_chunk": float(np.percentile(samples, 95)),
            "first_to_last_exposure_ms": float((stamps[CLIP - 1] - stamps[0]) / 1e6),
        }
        if a.device == "cuda":
            metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        (a.out / "latency.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
