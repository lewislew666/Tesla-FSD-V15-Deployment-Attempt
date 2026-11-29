"""Train and score a four-frame, seven-camera conditional MeanFlow pilot."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F

CLIP = 4
VIEWS = ("forward", "rearward")


class RingFlow(nn.Module):
    def __init__(self, feature_channels=None):
        super().__init__()
        self.encoder = (
            nn.Conv2d(feature_channels, 32, 1)
            if feature_channels
            else nn.Sequential(
                nn.Conv2d(3, 24, 5, stride=4, padding=2),
                nn.SiLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((6, 10)),
            )
        )
        # Camera slots are ordered. Each virtual pose learns its own spatial readout.
        self.fuse = nn.Conv2d(7 * 32, 64, 1)
        self.history = nn.Conv2d(64, 64, 3, padding=1)
        self.decode = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(size=(40, 40), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 6, 3, padding=1),
            nn.Sigmoid(),
        )
        self.correction = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 3, 3, padding=1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def condition(self, ring):
        frames, cameras, channels, height, width = ring.shape
        patches = self.encoder(ring.reshape(-1, channels, height, width))
        current = self.fuse(patches.reshape(frames, cameras * 32, 6, 10))
        counts = torch.arange(1, frames + 1, device=ring.device)[:, None, None, None]
        history = current.cumsum(dim=0) / counts
        return self.decode(current + self.history(history)).reshape(
            frames * 2, 3, 40, 40
        )

    def velocity(self, z, r, t, guide):
        times = torch.cat((r, t), dim=1).expand(-1, -1, *z.shape[-2:])
        return (z - guide) / (0.2 + 0.8 * t) + self.correction(
            torch.cat((z, guide, times), dim=1)
        )

    def generate(self, noise, guide):
        t = torch.ones_like(noise[:, :1, :1, :1])
        return (noise - self.velocity(noise, t * 0, t, guide)).clamp(0, 1)

    def objective(self, guide, target, mask):
        # Area pooling excludes unsupported high-resolution pixels at boundaries.
        weight = F.avg_pool2d(mask, 4)
        rgb = F.avg_pool2d(target * mask, 4) / weight.clamp_min(1e-6)
        noise = torch.randn_like(rgb)
        times = torch.rand(2, len(rgb), 1, 1, 1, device=rgb.device).sort(dim=0).values
        r, t = times.unbind(0)
        tangent = noise - rgb
        z = rgb + t * tangent
        u, du = torch.func.jvp(
            lambda x, s: self.velocity(x, r, s, guide),
            (z, t),
            (tangent, torch.ones_like(t)),
        )
        flow = (u - (tangent - (t - r) * du).detach()).square()
        endpoint = (self.generate(noise, guide) - rgb).abs()
        return ((flow + 3 * endpoint) * weight).sum() / (3 * weight.sum().clamp_min(1))


def load_split(data, split, feature_dir):
    clips = {}
    for path in sorted((data / split).glob("*.npz")):
        with np.load(path) as data_file:
            timestamps = data_file["timestamps"]
            times = timestamps[:, 0]
            ring, target, mask = (
                torch.from_numpy(data_file[k]) for k in ("ring", "target", "mask")
            )
        if (
            len(ring) < CLIP
            or ring.shape[1:] != (7, 96, 160, 3)
            or target.shape != (len(ring), 2, 160, 160, 3)
            or mask.shape != target.shape[:-1]
        ):
            raise ValueError(f"Invalid clip dimensions in {path}")
        patches = None
        if feature_dir:
            with np.load(feature_dir / split / path.name) as cache:
                patches = torch.from_numpy(cache["patches"])
                if (
                    patches.ndim != 5
                    or patches.shape[:2] != ring.shape[:2]
                    or patches.shape[-2:] != (6, 10)
                    or not np.array_equal(timestamps, cache["timestamps"])
                ):
                    raise ValueError(f"Feature cache mismatch in {path.name}")
        clips[path.stem] = (
            ring.permute(0, 1, 4, 2, 3),
            target.permute(0, 1, 4, 2, 3),
            mask.unsqueeze(2),
            times,
            patches,
        )
    if not clips:
        raise ValueError(f"No prepared logs in {data / split}")
    return clips


def batch(log, start, device):
    ring, target, mask = (v[start : start + CLIP].to(device).float() for v in log[:3])
    inputs = (
        ring / 255
        if log[4] is None
        else log[4][start : start + CLIP].to(device).float()
    )
    return inputs, target.flatten(0, 1) / 255, mask.flatten(0, 1)


def preview_frame(ring, target, pred, mask, elapsed_ms):
    def rgb(tensor):
        arr = tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((arr * 255).round().astype("uint8"))

    canvas = Image.new("RGB", (672, 292), "#101820")
    draw = ImageDraw.Draw(canvas)
    for j, name in enumerate(
        (
            "Front",
            "Front left",
            "Front right",
            "Side left",
            "Side right",
            "Rear left",
            "Rear right",
        )
    ):
        canvas.paste(
            rgb(ring[j]).resize((92, 55), Image.Resampling.BILINEAR), (96 * j + 2, 22)
        )
        draw.text((96 * j + 3, 5), name, fill="#edf5fa")
    for j, (tensor, label) in enumerate(
        (
            (target[0], "Forward / projection"),
            (pred[0] * mask[0], "Forward / one step"),
            (target[1], "Rearward / projection"),
            (pred[1] * mask[1], "Rearward / one step"),
        )
    ):
        x = 168 * j + 4
        draw.text((x, 91), label, fill="#edf5fa")
        canvas.paste(rgb(tensor), (x, 111))
    draw.text(
        (5, 276),
        f"AV2 validation   +{elapsed_ms:.0f} ms   |   Black = outside projection support",
        fill="#b9c4ce",
    )
    return canvas


@torch.no_grad()
def evaluate(model, val, train, device, out):
    summed = torch.zeros(2, 3, 160, 160)
    count = torch.zeros(2, 1, 160, 160)
    for _, target, mask, _, _ in train.values():
        summed += (target.float() / 255 * mask).sum(0)
        count += mask.sum(0)
    # Unobserved template pixels take the mean color of that training view.
    color = summed.sum((-2, -1), keepdim=True) / count.sum(
        (-2, -1), keepdim=True
    ).clamp_min(1)
    baseline = torch.where(count > 0, summed / count.clamp_min(1), color).to(device)
    totals = torch.zeros(3, 2, dtype=torch.float64, device=device)
    frames = 0
    torch.manual_seed(993)
    for name, log in val.items():
        animation = []
        for start in range(0, len(log[0]), CLIP):
            # Include the tail exactly once, supplying real past frames as context.
            end = min(start + CLIP, len(log[0]))
            ring, target, mask = batch(log, end - CLIP, device)
            guide = model.condition(ring)
            pred = F.interpolate(
                model.generate(torch.randn_like(guide), guide),
                (160, 160),
                mode="bilinear",
                align_corners=False,
            )
            for i in range(start - (end - CLIP), CLIP):
                pair = slice(2 * i, 2 * i + 2)
                animation.append(
                    preview_frame(
                        log[0][end - CLIP + i].float() / 255,
                        target[pair],
                        pred[pair],
                        mask[pair],
                        (log[3][end - CLIP + i] - log[3][0]) / 1e6,
                    )
                )
            target, mask, pred = (
                x.unflatten(0, (CLIP, 2))[start - (end - CLIP) :]
                for x in (target, mask, pred)
            )
            axes = (0, 2, 3, 4)
            totals[0] += ((pred - target).abs() * mask).sum(axes)
            totals[1] += ((baseline - target).abs() * mask).sum(axes)
            totals[2] += 3 * mask.sum(axes)
            frames += end - start
        stamps = log[3]
        # Subtract nanosecond timestamps before rounding to animation milliseconds.
        offsets = np.rint((stamps - stamps[0]) / 1e6).astype(int)
        durations = np.diff(offsets).tolist()
        animation[0].save(
            out / f"{name}.webp",
            save_all=True,
            append_images=animation[1:],
            duration=durations + [durations[-1]],
            loop=0,
            quality=90,
        )
    if (totals[2] == 0).any():
        raise ValueError("Validation has an empty view")
    return {
        view: {
            "masked_mae": float(totals[0, i] / totals[2, i]),
            "training_mean_mae": float(totals[1, i] / totals[2, i]),
            "coverage": float(totals[2, i] / (3 * frames * 160**2)),
        }
        for i, view in enumerate(VIEWS)
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--features", type=Path, help="Frozen DINOv3 caches produced by encode.py"
    )
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    if a.steps < 1 or (a.device == "cuda" and not torch.cuda.is_available()):
        p.error("Use a positive step count and an available device.")
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    train, val = [load_split(a.data, s, a.features) for s in ("train", "val")]
    if train.keys() & val.keys():
        raise ValueError("Training and validation share a log")
    a.out.mkdir(parents=True, exist_ok=True)
    feature_sample = next(iter(train.values()))[4]
    model = RingFlow(feature_sample.shape[2] if a.features else None).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    logs = list(train.values())
    start = time.monotonic()
    for step in range(1, a.steps + 1):
        log = rng.choice(logs)
        inputs, target, mask = batch(
            log, rng.randrange(len(log[0]) - CLIP + 1), a.device
        )
        loss = model.objective(model.condition(inputs), target, mask)
        if not torch.isfinite(loss):
            raise ArithmeticError(f"Nonfinite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == a.steps:
            print(f"Update {step}, loss {loss.item():.4f}", flush=True)
    if a.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    metrics = {
        "device": a.device,
        "torch": str(torch.__version__),
        "seed": a.seed,
        "steps": a.steps,
        "encoder": "cached_dinov3" if a.features else "rgb_cnn",
        "parameters": sum(x.numel() for x in model.parameters()),
        "training_seconds": elapsed,
        "splits": {
            s: {k: len(v[0]) for k, v in logs.items()}
            for s, logs in (("train", train), ("val", val))
        },
        "views": evaluate(model.eval(), val, train, a.device, a.out),
    }
    if a.device == "cuda":
        metrics.update(
            gpu=torch.cuda.get_device_name(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
    torch.save(model.state_dict(), a.out / "ring-flow.pt")
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics["views"], indent=2))


if __name__ == "__main__":
    main()
