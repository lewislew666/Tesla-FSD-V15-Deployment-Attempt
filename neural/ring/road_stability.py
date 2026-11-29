"""Compare adjacent rendered frames after aligning a fixed road patch by ego motion."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from occupancy import apply, transform
from PIL import Image
from prepare import virtual_camera
from pyarrow import feather


def road_error(before, after, next_from_current, direction):
    eye, axes = virtual_camera(direction)
    y, x = np.indices((160, 160))
    ray = (
        np.stack(((x - 79.5) / 152, (y - 79.5) / 152, np.ones_like(x)), axis=-1) @ axes
    )
    ground = eye + ray * 4.5 / np.maximum(-ray[..., 2, None], 0.001)
    moved = apply(ground, next_from_current)
    local = (moved - eye) @ axes.T
    u, v = (
        152 * local[..., :2] / np.maximum(local[..., 2, None], 0.1) + 79.5
    ).transpose(2, 0, 1)
    keep = (
        (direction * ground[..., 0] > 3)
        & (direction * ground[..., 0] < 12)
        & (abs(ground[..., 1]) < 3)
        & (direction * moved[..., 0] > 3)
        & (abs(moved[..., 1]) < 3)
        & (local[..., 2] > 0.1)
        & (u > 1)
        & (u < 158)
        & (v > 1)
        & (v < 158)
    )
    if not keep.any():
        raise ValueError("No common road pixels for this camera motion")
    aligned = cv2.remap(after, u.astype("f"), v.astype("f"), cv2.INTER_LINEAR)
    return np.abs(aligned.astype(float) - before)[keep].mean()


def measure(folder, poses, stamps):
    errs = []
    previous = None
    with Image.open(folder / "views.webp") as video:
        if video.n_frames != len(stamps):
            raise ValueError("Frame count mismatch")
        for i, ts in enumerate(stamps):
            video.seek(i)
            views = np.split(np.array(video.convert("RGB")), 2, axis=1)
            current = [
                cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA) for im in views
            ]
            if previous is not None:
                motion = np.linalg.solve(poses[ts], poses[stamps[i - 1]])
                errs.append(
                    [
                        road_error(a, b, motion, d)
                        for a, b, d in zip(previous, current, (1, -1))
                    ]
                )
            previous = current
    return dict(zip(("forward", "rearward"), np.mean(errs, axis=0).round(3).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "poses", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    old, new = [
        json.loads((folder / "demo.json").read_text())
        for folder in (args.before, args.after)
    ]
    for key in ("source_timestamps_ns", "mp4_pts_us", "duration_s"):
        if old[key] != new[key]:
            raise ValueError(f"Runs differ in {key}")
    stamps = old["source_timestamps_ns"]
    poses = {
        r["timestamp_ns"]: transform(r)
        for r in feather.read_table(args.poses).to_pylist()
    }
    result = {
        "adjacent_pairs": len(stamps) - 1,
        "comparison_size": [160, 160],
        "metric": "mean absolute RGB difference on pose-aligned ground, 0 to 255",
        "previous": measure(args.before, poses, stamps),
        "updated": measure(args.after, poses, stamps),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
