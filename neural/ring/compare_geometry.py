"""Measure direct calibration-based warping of the same low-resolution ring input."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from prepare import CAMS, render
from pyarrow import feather


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    error = np.zeros(2)
    supported = np.zeros(2)
    paths = sorted((a.data / "val").glob("*.npz"))
    if not paths:
        p.error("Prepare validation logs first.")
    for path in paths:
        calib = a.cache / "datasets/av2/sensor/val" / path.stem / "calibration"

        def read(folder, name):
            rows = feather.read_table(folder / (name + ".feather")).to_pylist()
            return {r["sensor_name"]: r for r in rows}

        intr = read(calib, "intrinsics")
        extr = read(calib, "egovehicle_SE3_sensor")
        with np.load(path) as pack:
            ring, target, masks = (pack[k] for k in ("ring", "target", "mask"))
        for cam in CAMS:
            k = intr[cam]
            sx, sy = ring.shape[3] / k["width_px"], ring.shape[2] / k["height_px"]
            k["fx_px"] *= sx
            k["fy_px"] *= sy
            k["cx_px"] = (k["cx_px"] + 0.5) * sx - 0.5
            k["cy_px"] = (k["cy_px"] + 0.5) * sy - 0.5
        for t, images in enumerate(ring):
            direct = np.stack([render(images, intr, extr, d)[0] for d in (1, -1)])
            mask = masks[t, ..., None]
            error += (np.abs(direct.astype(float) - target[t]) * mask).sum(
                axis=(1, 2, 3)
            ) / 255
            supported += 3 * mask.sum(axis=(1, 2, 3))
            if t == 0:
                canvas = Image.new("RGB", (672, 192), "#101820")
                draw = ImageDraw.Draw(canvas)
                for j, (frame, label) in enumerate(
                    (
                        (target[t, 0], "Forward / target"),
                        (direct[0], "Forward / direct warp"),
                        (target[t, 1], "Rearward / target"),
                        (direct[1], "Rearward / direct warp"),
                    )
                ):
                    canvas.paste(Image.fromarray(frame), (4 + j * 168, 27))
                    draw.text((4 + j * 168, 7), label, fill="white")
                canvas.save(a.out / (path.stem + ".jpg"), quality=92)
    result = dict(zip(("forward", "rearward"), (error / supported).tolist()))
    (a.out / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
