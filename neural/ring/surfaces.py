"""Inverse texture mapping for the two AV2 virtual cameras."""

import cv2
import numpy as np
from prepare import CAMS, virtual_camera

SIZE = 384
GRID = 96


def rays(size, axes):
    y, x = np.indices((size, size), dtype=np.float32)
    f = size * 152 / 160
    return (
        np.stack(
            ((x + 0.5 - size / 2) / f, (y + 0.5 - size / 2) / f, np.ones_like(x)), -1
        )
        @ axes
    )


def surface_depth(points, direction):
    eye, axes = virtual_camera(direction)
    eye, axes = eye.astype("f"), axes.astype("f")
    ray = rays(GRID, axes)
    # Fit a plane to low road returns in the current ego coordinate system.
    road = points[
        (np.abs(points[:, 1]) < 5) & (points[:, 2] > -1.2) & (points[:, 2] < 0.35)
    ]
    plane = np.zeros(3)
    if len(road) >= 30:
        design = np.column_stack((road[:, :2], np.ones(len(road))))
        good = np.ones(len(road), bool)
        for _ in range(3):
            if good.sum() < 20:
                break
            plane = np.linalg.lstsq(design[good], road[good, 2], rcond=None)[0]
            good = np.abs(design @ plane - road[:, 2]) < 0.18
        plane[:2] = np.clip(plane[:2], -0.1, 0.1)
    numerator = eye[2] - plane[2] - plane[:2] @ eye[:2]
    proxy = np.minimum(
        75.0, numerator / np.maximum(ray[..., :2] @ plane[:2] - ray[..., 2], 0.001)
    )
    # Fit vertical street-side planes from binned elevated returns. Using one
    # plane for neighboring rays keeps a straight facade straight in the warp.
    forward = (points[:, 0] - eye[0]) * direction
    for sign in (-1, 1):
        side = sign * points[:, 1]
        candidates = (
            (side > 3.5)
            & (side < 24)
            & (points[:, 2] > 1.3)
            & (points[:, 2] < 8)
            & (forward > -6)
            & (forward < 44)
        )
        xs = points[candidates, 0]
        ys = side[candidates]
        if len(xs) < 40:
            continue
        centers = []
        widths = []
        for bin_id in np.unique(np.floor(xs / 3)):
            sel = np.floor(xs / 3) == bin_id
            if sel.sum() >= 8:
                centers.append(np.median(xs[sel]))
                widths.append(np.median(ys[sel]))
        slope = 0.0
        width = np.median(ys)
        if len(centers) >= 3:
            centers = np.asarray(centers)
            widths = np.asarray(widths)
            dx = centers[:, None] - centers
            use = dx > 5
            if use.any():
                slope = np.clip(
                    np.median((widths[:, None] - widths)[use] / dx[use]), -0.35, 0.35
                )
                width = np.median(widths - slope * centers)
        plane_depth = max(3.0, width + slope * eye[0]) / np.maximum(
            sign * ray[..., 1] - slope * ray[..., 0], 0.001
        )
        proxy = np.minimum(proxy, plane_depth)

    # Estimate one continuous inverse-depth field, with support counted separately.
    local = (points - eye) @ axes.T
    local = local[local[:, 2] > 0.5]
    z = local[:, 2]
    uv = np.rint(GRID * 152 / 160 * local[:, :2] / z[:, None] + (GRID - 1) / 2).astype(
        int
    )
    inside = ((uv >= 0) & (uv < GRID)).all(1)
    u, v = uv[inside].T
    nearest = np.full((GRID, GRID), np.inf, "f")
    np.minimum.at(nearest, (v, u), z[inside])
    measured = 1 / nearest
    # Reject isolated foreground depths before estimating a local surface residual.
    padded = cv2.dilate(measured, np.ones((3, 3), np.uint8))
    smooth = cv2.medianBlur(padded, 5)
    consistent = (measured > 0) & (
        np.abs(measured - smooth) < (0.012 + 0.12 * measured)
    )
    density = cv2.GaussianBlur(consistent.astype("f"), (9, 9), 1.6)
    inv = cv2.GaussianBlur(measured * consistent, (9, 9), 1.6) / np.maximum(
        density, 1e-6
    )
    supported = density > 0.22
    confidence = np.clip((density - 0.10) / 0.40, 0, 1)
    # Bound the residual so noisy foreground returns cannot fold a facade or road.
    residual = cv2.GaussianBlur(
        np.clip(inv * proxy - 1, -0.09, 0.09) * confidence, (9, 9), 2.0
    )
    depth = proxy / (1 + residual)
    depth = cv2.resize(
        depth.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR
    )
    support = cv2.resize(
        supported.astype("uint8"), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    return eye + rays(SIZE, axes) * depth[..., None], support, eye


def texture_view(points, direction, observations, city_from_ego, intr):
    xyz, supported, eye = surface_depth(points, direction)
    total = np.zeros((SIZE, SIZE, 3), "f")
    weight = np.zeros((SIZE, SIZE), "f")
    for images, poses in observations:
        for camera, image, pose in zip(CAMS, images, poses):
            cam_from_ego = np.linalg.solve(pose, city_from_ego).astype("f")
            rot, t = cam_from_ego[:3, :3], cam_from_ego[:3, 3]
            cam = xyz @ rot.T + t
            z = cam[..., 2]
            k = intr[camera]
            h, w = image.shape[:2]
            u = (
                k["fx_px"] * cam[..., 0] / np.maximum(z, 0.05) + k["cx_px"] + 0.5
            ) * w / k["width_px"] - 0.5
            v = (
                k["fy_px"] * cam[..., 1] / np.maximum(z, 0.05) + k["cy_px"] + 0.5
            ) * h / k["height_px"] - 0.5
            # Exclude the recording vehicle along the lower sensor border.
            bottom = 0.88 * h
            edge = np.minimum.reduce([u / w, 1 - u / w, v / h, (bottom - v) / h])
            valid = (z > 0.3) & (edge > 0)
            if not valid.any():
                continue
            # Exclude source rays occluded by nearer occupied surfaces.
            pc = points @ rot.T + t
            pc = pc[pc[:, 2] > 0.3]
            tw, th = (w + 7) // 8, (h + 7) // 8
            px = (
                (k["fx_px"] * pc[:, 0] / pc[:, 2] + k["cx_px"] + 0.5)
                * tw
                / k["width_px"]
            ).astype(int)
            py = (
                (k["fy_px"] * pc[:, 1] / pc[:, 2] + k["cy_px"] + 0.5)
                * th
                / k["height_px"]
            ).astype(int)
            keep = (px >= 0) & (px < tw) & (py >= 0) & (py < th)
            front = np.full((th, tw), np.inf, "f")
            np.minimum.at(front, (py[keep], px[keep]), pc[keep, 2])
            front = 1 / np.maximum(cv2.medianBlur(1 / front, 3), 1e-8)
            src_depth = front[
                np.clip(((v + 0.5) * th / h).astype(int), 0, th - 1),
                np.clip(((u + 0.5) * tw / w).astype(int), 0, tw - 1),
            ]
            visibility = np.clip((src_depth - z + 1.2) / 0.8, 0, 1)
            angle = np.maximum(z, 0) / np.maximum(np.linalg.norm(cam, axis=-1), 0.01)
            separation = np.linalg.norm(rot @ eye + t)
            score = (
                valid
                * np.clip(edge * 14, 0, 1)
                * angle**12
                * visibility
                / (2 + separation) ** 2
            )
            # Sharpen view selection to avoid averaging displaced edges across exposures.
            score = (score * 50) ** 4
            sample = cv2.remap(image, u, v, cv2.INTER_LINEAR)
            total += score[..., None] * sample
            weight += score
    mask = weight > 1e-13
    rgb = np.uint8(
        np.clip(total / np.maximum(weight[..., None], 1e-13), 0, 255).round()
    )
    return rgb, mask, supported
