"""Composite measured voxels, ring RGB and one-step RGB, then draw the metric Model Y."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from prepare import virtual_camera

CHASE = Path(__file__).resolve().parents[1] / "chase"
sys.path.insert(0, str(CHASE))
from model_y import SCALE, model_y


def vehicle_view(direction):
    eye, axes = virtual_camera(direction)

    def screen(body):
        right, forward, up = np.asarray(body).T
        ego = np.stack((forward, -right, up), axis=-1)
        xyz = (ego - eye) @ axes.T
        xy = 152 * xyz[:, :2] / xyz[:, 2, None] + 79.5
        return np.rint(SCALE * xy).astype(np.int32), xyz[:, 2]

    return model_y(screen=screen, size=(160, 160), front_view=direction < 0)


class OccupancyView:
    def __init__(self, path, stamps):
        with np.load(path) as pack:
            if not np.array_equal(stamps, pack["timestamps"]):
                raise ValueError("Occupancy guidance has different camera timestamps")
            self.guide, self.mask = pack["guide"], pack["mask"]
            self.warp, self.warp_mask = pack["warp"], pack["warp_mask"]
        expected = (len(stamps), 2, 160, 160)
        if any(
            im.shape != expected + (3,) or im.dtype != np.uint8
            for im in (self.guide, self.warp)
        ):
            raise ValueError("Expected uint8 RGB guidance for two 160-pixel views")
        if any(
            m.shape != expected or m.dtype != bool for m in (self.mask, self.warp_mask)
        ):
            raise ValueError("Invalid camera support masks")
        self.cars = np.stack([vehicle_view(d) for d in (1, -1)])
        self.alpha = self.cars[..., 3:4].astype(np.float32) / 255

    def composite(self, i, learned):
        background = np.where(self.warp_mask[i, ..., None], self.warp[i], learned)
        background = np.where(self.mask[i, ..., None], self.guide[i], background)
        return np.uint8(
            np.rint(background * (1 - self.alpha) + self.cars[..., :3] * self.alpha)
        )


def font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def panel(i, elapsed, ring, views, occ):
    canvas = Image.new("RGB", (928, 534), "#10171d")
    draw = ImageDraw.Draw(canvas)
    light = "#e7edf0"
    draw.text(
        (16, 11), "Model Y   /   Occupancy reconstruction", fill=light, font=font(21)
    )
    draw.text((768, 15), f"AV2    {elapsed:05.2f} s", fill="#a7c2cc", font=font(17))
    for j, name in enumerate(("Forward chase view", "Rearward view")):
        x = 16 + 312 * j
        draw.text((x, 49), name, fill=light, font=font(16))
        canvas.paste(
            Image.fromarray(views[j]).resize((300, 300), Image.Resampling.BILINEAR),
            (x, 75),
        )
        y = 76 + 150 * j
        measured = Image.fromarray(occ.guide[i, j]).resize(
            (138, 138), Image.Resampling.NEAREST
        )
        canvas.paste(measured, (652, y))
        label = ("Forward", "Rearward")[j]
        draw.text((798, y + 43), label, fill=light, font=font(15))
        draw.text(
            (798, y + 66),
            f"{occ.mask[i, j].mean():.0%} covered",
            fill="#8acbbb",
            font=font(14),
        )
    draw.text((652, 49), "Measured surfaces", fill=light, font=font(16))
    draw.text((16, 395), "Recorded cameras", fill=light, font=font(16))
    for j, (im, label) in enumerate(
        zip(
            ring,
            (
                "Front",
                "Front left",
                "Front right",
                "Side left",
                "Side right",
                "Rear left",
                "Rear right",
            ),
        )
    ):
        x = 16 + j * 129
        canvas.paste(
            Image.fromarray(im).resize((124, 74), Image.Resampling.BILINEAR), (x, 422)
        )
        draw.text((x, 502), label, fill="#b8c9d1", font=font(13))
    return canvas


def save_demo(frames, stamps, out, occ):
    from render import encode

    pts = np.rint((stamps - stamps[0]) / 1000).astype(int)
    gaps = np.diff(pts)
    total_us = round((pts[-1] + np.median(gaps)) / 1000) * 1000
    durations = np.r_[gaps, total_us - pts[-1]]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        for i, frame in enumerate(frames):
            frame.save(folder / f"occ-{i:03d}.png")
        encode(folder, "occ", pts, durations, out / "model-y-occupancy.mp4")
    # Sum rounded presentation times instead of rounding every interval separately.
    delays = np.diff(np.rint(np.r_[pts, total_us] / 1000).astype(int)).tolist()
    frames[0].save(
        out / "model-y-occupancy.webp",
        save_all=True,
        append_images=frames[1:],
        duration=delays,
        loop=0,
        method=4,
        quality=80,
    )
    stats = {
        "frames": len(frames),
        "duration_s": total_us / 1e6,
        "source_timestamps_ns": stamps.tolist(),
        "mp4_pts_us": pts.tolist(),
        "view_order": ["forward", "rearward"],
        "occupancy_fraction": occ.mask.mean(axis=(0, 2, 3)).tolist(),
        "ring_warp_fraction": (~occ.mask & occ.warp_mask).mean(axis=(0, 2, 3)).tolist(),
        "learned_fraction": (~occ.mask & ~occ.warp_mask).mean(axis=(0, 2, 3)).tolist(),
    }
    (out / "demo.json").write_text(json.dumps(stats, indent=2) + "\n")
