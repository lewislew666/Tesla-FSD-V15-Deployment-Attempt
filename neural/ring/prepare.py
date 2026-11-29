"""Fetch small calibrated AV2 ring-camera clips and build two virtual-camera proxies."""

import argparse
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
from pyarrow import feather
from scipy.spatial.transform import Rotation

BUCKET = "https://argoverse.s3.amazonaws.com/"
CAMS = [
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
]


def request(url):
    # curl rewinds a regular output file on retry after an interrupted transfer.
    with tempfile.NamedTemporaryFile() as payload:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "90",
                "-o",
                payload.name,
                url,
            ],
            check=True,
        )
        return payload.read()


def listing(prefix, folders=False, limit=1000):
    query = {"list-type": "2", "prefix": prefix, "max-keys": limit}
    if folders:
        query["delimiter"] = "/"
    root = ET.fromstring(request(BUCKET + "?" + urlencode(query)))
    tag = "{*}CommonPrefixes/{*}Prefix" if folders else "{*}Contents/{*}Key"
    return [e.text for e in root.findall(tag)]


def fetch(local, key):
    path = local / key
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(request(BUCKET + key))
        tmp.replace(path)
    return path


def virtual_camera(direction):
    """Return eye and the right, down, forward axes in AV2 ego coordinates."""
    a = np.deg2rad(23)
    axes = np.array(
        [
            [0, -direction, 0],
            [-direction * np.sin(a), 0, -np.cos(a)],
            [direction * np.cos(a), 0, -np.sin(a)],
        ]
    )
    return np.array([-8 * direction, 0, 4.5]), axes


def render(images, intrinsics, extrinsics, direction):
    # Ego axes are forward, left, up. Use ground intersections below the
    # horizon and a finite far plane elsewhere. This is approximate geometry.
    size = 160
    y, x = np.indices((size, size))
    eye, axes = virtual_camera(direction)
    ray = (
        np.stack(
            [(x + 0.5 - size / 2) / 152, (y + 0.5 - size / 2) / 152, np.ones_like(x)],
            -1,
        )
        @ axes
    )
    distance = np.minimum(75, eye[2] / np.maximum(-ray[..., 2], 0.001))
    xyz = eye + ray * distance[..., None]
    weights = []
    samples = []
    for camera, image in zip(CAMS, images):
        k, e = intrinsics[camera], extrinsics[camera]
        rot = Rotation.from_quat([e[n] for n in ("qx", "qy", "qz", "qw")]).as_matrix()
        pts = (xyz - [e[n] for n in ("tx_m", "ty_m", "tz_m")]) @ rot
        z = pts[..., 2]
        u = k["fx_px"] * pts[..., 0] / np.maximum(z, 0.01) + k["cx_px"]
        v = k["fy_px"] * pts[..., 1] / np.maximum(z, 0.01) + k["cy_px"]
        h, w = image.shape[:2]
        margin = np.minimum.reduce([u / w, (w - 1 - u) / w, v / h, (h - 1 - v) / h])
        weight = (
            np.clip(margin * 10, 0, 1)
            * (z > 0)
            * np.maximum(z, 0)
            / np.maximum(np.linalg.norm(pts, axis=-1), 0.01)
        )
        samples.append(cv2.remap(image, u.astype("f"), v.astype("f"), cv2.INTER_LINEAR))
        weights.append(weight)
    weights = np.stack(weights)
    den = weights.sum(0)
    frame = (np.stack(samples) * weights[..., None]).sum(0) / np.maximum(
        den[..., None], 1e-8
    )
    return np.uint8(frame.round()), den > 0.01


def prepare(prefix, out, cache, count):
    log = prefix.rstrip("/").split("/")[-1]
    split = prefix.split("/")[-3]
    with ThreadPoolExecutor(7) as pool:
        keys = list(
            pool.map(lambda c: listing(prefix + "sensors/cameras/" + c + "/"), CAMS)
        )
    times = [
        np.array(sorted(int(Path(k).stem) for k in seq if k.endswith(".jpg")))
        for seq in keys
    ]
    start = (len(times[0]) - count) // 2
    if start < 0:
        raise ValueError(f"Too few frames in {log}")
    stamps = times[0][start : start + count]
    matched = np.stack([t[np.abs(t[:, None] - stamps).argmin(0)] for t in times], 1)
    if np.abs(matched - stamps[:, None]).max() > 25_000_000 or np.any(
        np.diff(matched, axis=0) <= 0
    ):
        raise ValueError(f"Unsynchronized cameras in {log}")

    def calibration(name):
        rows = feather.read_table(
            fetch(cache, prefix + "calibration/" + name + ".feather")
        ).to_pylist()
        return {r["sensor_name"]: r for r in rows}

    intr = calibration("intrinsics")
    extr = calibration("egovehicle_SE3_sensor")
    rings, targets, masks = [], [], []
    with ThreadPoolExecutor(7) as pool:
        for group in matched:
            paths = list(
                pool.map(
                    lambda pair: fetch(
                        cache, prefix + f"sensors/cameras/{pair[0]}/{pair[1]}.jpg"
                    ),
                    zip(CAMS, group),
                )
            )
            images = [
                cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) for path in paths
            ]
            rings.append(
                [
                    cv2.resize(im, (160, 96), interpolation=cv2.INTER_AREA)
                    for im in images
                ]
            )
            views = [render(images, intr, extr, d) for d in (1, -1)]
            targets.append([v[0] for v in views])
            masks.append([v[1] for v in views])
    folder = out / split
    folder.mkdir(exist_ok=True, parents=True)
    tmp = folder / (log + ".tmp.npz")
    np.savez_compressed(
        tmp,
        ring=np.array(rings),
        target=np.array(targets),
        mask=np.array(masks),
        timestamps=matched,
        cameras=CAMS,
    )
    tmp.replace(folder / (log + ".npz"))
    print(split, log, "frames", count, "coverage", np.mean(masks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--train-logs", type=int, default=4)
    p.add_argument("--val-logs", type=int, default=2)
    p.add_argument("--frames", type=int, default=8)
    a = p.parse_args()
    if a.frames < 4 or not all(1 <= n <= 1000 for n in (a.train_logs, a.val_logs)):
        p.error("Use at least four frames and 1–1000 logs per split.")
    for split, n in [("train", a.train_logs), ("val", a.val_logs)]:
        logs = listing(f"datasets/av2/sensor/{split}/", True, n)
        if len(logs) != n:
            raise ValueError(f"Found only {len(logs)} {split} logs")
        for prefix in logs:
            prepare(prefix, a.out, a.cache, a.frames)
