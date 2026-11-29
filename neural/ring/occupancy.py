"""Build camera-only AV2 occupancy guidance with the repository's KITTI stereo baseline."""

import argparse
import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from prepare import CAMS, fetch, listing, render, virtual_camera
from pyarrow import feather
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baselines/stereo"))
from demo import stereo
from kitti import ORIGIN, STEP, occupancy, voxel_projection

STEREO = ["stereo_front_left", "stereo_front_right"]
SIZE = (1024, 775)


def transform(row):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat(
        [row[k] for k in ("qx", "qy", "qz", "qw")]
    ).as_matrix()
    mat[:3, 3] = [row[k] for k in ("tx_m", "ty_m", "tz_m")]
    return mat


def apply(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


class StereoRig:
    def __init__(self, intr, extr):
        left, right = [transform(extr[c]) for c in STEREO]
        right_from_left = np.linalg.inv(right) @ left
        matrices = []
        for c in STEREO:
            k = intr[c]
            sx, sy = SIZE[0] / k["width_px"], SIZE[1] / k["height_px"]
            matrices.append(
                np.array(
                    [
                        [k["fx_px"] * sx, 0, (k["cx_px"] + 0.5) * sx - 0.5],
                        [0, k["fy_px"] * sy, (k["cy_px"] + 0.5) * sy - 0.5],
                        [0, 0, 1],
                    ]
                )
            )
        rotations = cv2.stereoRectify(
            matrices[0],
            None,
            matrices[1],
            None,
            SIZE,
            right_from_left[:3, :3].copy(),
            right_from_left[:3, 3:4].copy(),
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        r1, r2, p1, p2 = rotations[:4]
        self.maps = [
            cv2.initUndistortRectifyMap(k, None, r, p[:, :3], SIZE, cv2.CV_32FC1)
            for k, r, p in zip(matrices, (r1, r2), (p1, p2))
        ]
        self.fb = float(p1[0, 3] - p2[0, 3])
        if self.fb <= 0:
            raise ValueError("Expected a horizontal left/right rig")
        self.lookup = voxel_projection(p1[:, :3], SIZE[::-1])
        # KITTI voxel axes (right, forward, up) to AV2 ego (forward, left, up).
        self.ego_from_grid = left.copy()
        self.ego_from_grid[:3, :3] = (
            left[:3, :3] @ r1.T @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        )

    def reconstruct(self, pair):
        rect = [
            cv2.remap(
                cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA),
                *maps,
                cv2.INTER_LINEAR,
            )
            for im, maps in zip(pair, self.maps)
        ]
        depth = stereo(*rect, self.fb, 40.0, 128)
        grid, points, rgb = occupancy(depth, rect[0], self.lookup)
        ego = apply(points, self.ego_from_grid)
        keep = (abs(ego[:, 1]) > 1.15) | (ego[:, 0] > 4) | (ego[:, 0] < -2.5)
        return grid, ego[keep], rgb[keep]


def color_surfaces(city_points, stereo_rgb, images, intr, city_from_cams):
    """Sample the most front-facing ring observation at each measured surface."""
    rgb = stereo_rgb.copy()
    best = np.zeros(len(rgb))
    for cam, image, pose in zip(CAMS, images, city_from_cams):
        pts = apply(city_points, np.linalg.inv(pose))
        z = pts[:, 2]
        k = intr[cam]
        u = np.rint(k["fx_px"] * pts[:, 0] / np.maximum(z, 0.01) + k["cx_px"]).astype(
            int
        )
        v = np.rint(k["fy_px"] * pts[:, 1] / np.maximum(z, 0.01) + k["cy_px"]).astype(
            int
        )
        h, w = image.shape[:2]
        ids = np.flatnonzero((z > 0.2) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        # Cull farther surfaces competing for the same eight-pixel source tile.
        bins_w = (w + 7) // 8
        bins = (v[ids] // 8) * bins_w + u[ids] // 8
        nearest = np.full(bins_w * ((h + 7) // 8), np.inf)
        np.minimum.at(nearest, bins, z[ids])
        ids = ids[z[ids] <= nearest[bins] + STEP]
        score = z[ids] / np.linalg.norm(pts[ids], axis=1)
        use = score > best[ids]
        best[ids[use]] = score[use]
        ids = ids[use]
        rgb[ids] = image[v[ids], u[ids]]
    return rgb


def raster(points, colors, direction):
    eye, axes = virtual_camera(direction)
    local = (points - eye) @ axes.T
    local, colors = local[local[:, 2] > 0.3], colors[local[:, 2] > 0.3]
    z = local[:, 2]
    xy = np.rint(152 * local[:, :2] / z[:, None] + 79.5).astype(int)
    # Rasterize each occupied cell with a depth-scaled footprint and z-buffer.
    radius = np.clip(np.ceil(152 * STEP * 0.5 / z), 1, 4).astype(int)
    order = np.argsort(z)
    xy, radius, colors = xy[order], radius[order], colors[order]
    rank = np.arange(len(colors), dtype=np.float32)
    # Keep a four-pixel border so splats centered just outside the view survive.
    idx = xy + 4
    inside = ((idx >= 0) & (idx < 168)).all(axis=1)
    best = np.full((168, 168), np.inf, np.float32)
    for r in range(1, 5):
        sel = inside & (radius == r)
        layer = np.full_like(best, np.inf)
        x, y = idx[sel].T
        np.minimum.at(layer, (y, x), rank[sel])
        dy, dx = np.ogrid[-r : r + 1, -r : r + 1]
        disk = np.uint8(dx * dx + dy * dy <= r * r)
        layer = cv2.erode(layer, disk, borderType=cv2.BORDER_REPLICATE)
        best = np.minimum(best, layer)
    best = best[4:-4, 4:-4]
    mask = best < len(colors)
    image = np.zeros((160, 160, 3), np.uint8)
    image[mask] = colors[best[mask].astype(int)]
    return image, mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log", default="02678d04-cc9f-3148-9f95-1ba66347dff9")
    p.add_argument("--split", choices=["train", "val"], default="val")
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--stride", type=int, default=2)
    args = p.parse_args()
    if args.frames < 4 or args.stride < 1:
        p.error("Use at least four frames and positive stride")
    base = f"datasets/av2/sensor/{args.split}/{args.log}/"
    names = CAMS + STEREO

    def times(c):
        keys = listing(base + "sensors/cameras/" + c + "/")
        return np.array(sorted(int(Path(k).stem) for k in keys if k.endswith(".jpg")))

    with ThreadPoolExecutor(12) as pool:
        times_by_camera = list(pool.map(times, names))
    span = args.frames * args.stride
    start = (len(times_by_camera[0]) - span) // 2
    if start < 0:
        raise ValueError("Requested interval exceeds log length")
    stamps = times_by_camera[0][start : start + span : args.stride]
    groups = np.stack(
        [t[np.abs(t[:, None] - stamps).argmin(0)] for t in times_by_camera], 1
    )
    if (
        np.abs(groups - stamps[:, None]).max() > 25_000_000
        or np.any(np.diff(groups, axis=0) <= 0)
        or np.any(groups[:, -1] != groups[:, -2])
    ):
        raise ValueError("Invalid camera synchronization")

    def rows(key):
        return feather.read_table(
            fetch(args.cache, base + key + ".feather")
        ).to_pylist()

    intr, extr = [
        {r["sensor_name"]: r for r in rows("calibration/" + k)}
        for k in ("intrinsics", "egovehicle_SE3_sensor")
    ]
    rig = StereoRig(intr, extr)
    poses = {int(r["timestamp_ns"]): r for r in rows("city_SE3_egovehicle")}
    args.out.mkdir(parents=True, exist_ok=True)
    grid_dir = args.out / "grids"
    grid_dir.mkdir(exist_ok=True)
    history = deque()
    ring, warps, warp_masks, guides, masks, stats = [], [], [], [], [], []

    def download(item):
        c, t = item
        return fetch(args.cache, base + f"sensors/cameras/{c}/{t}.jpg")

    items = [pair for group in groups for pair in zip(names, group)]
    with ThreadPoolExecutor(20) as pool:
        paths = iter(pool.map(download, items))
        for i, group in enumerate(groups):
            images = [
                cv2.cvtColor(cv2.imread(str(next(paths))), cv2.COLOR_BGR2RGB)
                for _ in names
            ]
            ring.append(
                [
                    cv2.resize(im, (160, 96), interpolation=cv2.INTER_AREA)
                    for im in images[:7]
                ]
            )
            projected = [render(images[:7], intr, extr, d) for d in (1, -1)]
            warps.append([v[0] for v in projected])
            warp_masks.append([v[1] for v in projected])
            grid, pts, rgb = rig.reconstruct(images[-2:])
            city_from_stereo_ego = transform(poses[int(group[-1])])
            city_from_view_ego = transform(poses[int(group[0])])
            np.savez_compressed(
                grid_dir / f"{group[0]}.npz",
                grid=grid,
                origin=ORIGIN,
                voxel_m=STEP,
                city_from_grid=city_from_stereo_ego @ rig.ego_from_grid,
                stereo_timestamp_ns=group[-1],
            )
            city_points = apply(pts, city_from_stereo_ego)
            camera_poses = [
                transform(poses[int(t)]) @ transform(extr[c])
                for c, t in zip(CAMS, group)
            ]
            rgb = color_surfaces(city_points, rgb, images[:7], intr, camera_poses)
            history.append((group[-1], city_points, rgb))
            while history and history[0][0] < group[-1] - 2_000_000_000:
                history.popleft()
            pts = apply(
                np.concatenate([h[1] for h in history]),
                np.linalg.inv(city_from_view_ego),
            )
            colors = np.concatenate([h[2] for h in history])
            views = [raster(pts, colors, d) for d in (1, -1)]
            guides.append([v[0] for v in views])
            masks.append([v[1] for v in views])
            stats.append(
                {
                    "timestamp_ns": int(group[0]),
                    "occupied": int((grid == 1).sum()),
                    "free": int((grid == 0).sum()),
                    "unknown": int((grid < 0).sum()),
                    "coverage": [float(v[1].mean()) for v in views],
                }
            )
            if i % 10 == 0:
                print(i, stats[-1], flush=True)
    np.savez_compressed(
        args.out / "clip.npz", ring=ring, timestamps=groups[:, :7], cameras=CAMS
    )
    np.savez_compressed(
        args.out / "occupancy.npz",
        timestamps=groups[:, :7],
        guide=guides,
        mask=masks,
        warp=warps,
        warp_mask=warp_masks,
    )
    (args.out / "occupancy.json").write_text(
        json.dumps(
            {
                "log": args.log,
                "split": args.split,
                "voxel_m": STEP,
                "history_s": 2,
                "stereo_focal_baseline": rig.fb,
                "frames": stats,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
