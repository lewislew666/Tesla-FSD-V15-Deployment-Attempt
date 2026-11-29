"""Cache frozen DINOv3 patch features for each real AV2 camera and timestamp."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reality import SharedVision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "out", "checkpoint", "meta-repo"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    encoder = (
        SharedVision.from_checkpoint(str(args.checkpoint), meta_repo=args.meta_repo)
        .eval()
        .to(args.device)
    )
    for split in ("train", "val"):
        folder = args.out / split
        folder.mkdir(parents=True, exist_ok=True)
        for src in sorted((args.data / split).glob("*.npz")):
            with np.load(src) as pack:
                ring = torch.from_numpy(pack["ring"]).permute(0, 1, 4, 2, 3)
                stamps = pack["timestamps"]
            features = []
            for frame in ring:
                rgb = frame.to(args.device).float() / 255
                features.append(encoder.patch_grid(rgb).half().cpu().numpy())
            path = folder / src.name
            tmp = path.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                patches=np.stack(features),
                timestamps=stamps,
                checkpoint=args.checkpoint.name,
            )
            tmp.replace(path)
            print(split, src.stem, flush=True)


if __name__ == "__main__":
    main()
