"""Composite inverse-mapped camera texture and neural fill, then draw the metric Model Y."""

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from prepare import virtual_camera

CHASE = Path(__file__).resolve().parents[1] / "chase"
sys.path.insert(0, str(CHASE))
from model_y import SCALE, model_y


def vehicle_view(direction, size):
    eye, axes = virtual_camera(direction)

    def screen(body):
        right, forward, up = np.asarray(body).T
        ego = np.stack((forward, -right, up), axis=-1)
        xyz = (ego - eye) @ axes.T
        xy = size * 152 / 160 * xyz[:, :2] / xyz[:, 2, None] + (size - 1) / 2
        return np.rint(SCALE * xy).astype(np.int32), xyz[:, 2]

    return model_y(screen=screen, size=(size, size), front_view=direction < 0)


class OccupancyView:
    def __init__(self, path, stamps):
        with np.load(path) as pack:
            if not np.array_equal(stamps, pack["timestamps"]):
                raise ValueError("Occupancy guidance has different camera timestamps")
            if "texture" in pack:
                self.warp, self.warp_mask, self.mask = (
                    pack["texture"],
                    pack["visible"],
                    pack["support"],
                )
                self.legacy_guide = None
            else:
                self.legacy_guide, self.mask = pack["guide"], pack["mask"]
                self.warp, self.warp_mask = pack["warp"], pack["warp_mask"]
        size = self.warp.shape[2]
        expected = (len(stamps), 2, size, size)
        if self.warp.shape != expected + (3,) or self.warp.dtype != np.uint8:
            raise ValueError("Invalid ring texture images")
        if any(
            m.shape != expected or m.dtype != bool for m in (self.mask, self.warp_mask)
        ):
            raise ValueError("Invalid camera support masks")
        if self.legacy_guide is not None and (
            self.legacy_guide.shape != self.warp.shape
            or self.legacy_guide.dtype != np.uint8
        ):
            raise ValueError("Invalid occupancy guide images")
        self.cars = np.stack([vehicle_view(d, size) for d in (1, -1)])
        self.alpha = self.cars[..., 3:4].astype(np.float32) / 255

    def composite(self, i, learned):
        size = self.warp.shape[2]
        if learned.shape[1:3] != (size, size):
            learned = np.stack(
                [
                    cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)
                    for im in learned
                ]
            )
        background = np.where(self.warp_mask[i, ..., None], self.warp[i], learned)
        if self.legacy_guide is not None:
            background = np.where(
                self.mask[i, ..., None], self.legacy_guide[i], background
            )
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
    canvas = Image.new("RGB", (1104, 630), "#10171d")
    draw = ImageDraw.Draw(canvas)
    light = "#e7edf0"
    draw.text(
        (16, 11), "Model Y   /   Occupancy reconstruction", fill=light, font=font(21)
    )
    draw.text((944, 15), f"AV2    {elapsed:05.2f} s", fill="#a7c2cc", font=font(17))
    for j, name in enumerate(("Forward chase view", "Rearward view")):
        x = 16 + 398 * j
        draw.text((x, 49), name, fill=light, font=font(16))
        canvas.paste(
            Image.fromarray(views[j]).resize((384, 384), Image.Resampling.BILINEAR),
            (x, 75),
        )
        y = 76 + 195 * j
        measured = Image.fromarray(
            occ.legacy_guide[i, j]
            if occ.legacy_guide is not None
            else np.where(occ.mask[i, j, ..., None], occ.warp[i, j], 0)
        ).resize((166, 166), Image.Resampling.NEAREST)
        canvas.paste(measured, (816, y))
        label = ("Forward", "Rearward")[j]
        draw.text((988, y + 60), label, fill=light, font=font(15))
        draw.text(
            (988, y + 84),
            f"{occ.mask[i, j].mean():.0%} covered",
            fill="#8acbbb",
            font=font(14),
        )
    draw.text((816, 49), "Stereo-supported texture", fill=light, font=font(16))
    draw.text((16, 473), "Recorded cameras", fill=light, font=font(16))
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
        x = 16 + j * 154
        canvas.paste(
            Image.fromarray(im).resize((148, 89), Image.Resampling.BILINEAR), (x, 501)
        )
        draw.text((x, 597), label, fill="#b8c9d1", font=font(13))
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
