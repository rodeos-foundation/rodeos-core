from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    view_id: str
    projection_type: str
    image_size_wh: Tuple[int, int]
    fx: float
    fy: float
    cx: float
    cy: float
    world_to_camera_4x4: np.ndarray
    pixel_origin: str
    pixel_center_offset: float
    crop_applied: bool
    crop_rect_xywh: Tuple[int, int, int, int]
    resized_from_wh: Tuple[int, int]
    distortion_model: str
    distortion_coeffs: Tuple[float, ...]


def _is_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def validate_rigid_w2c_matrix(mat: np.ndarray, view_id: str, ortho_tol: float = 1e-3) -> np.ndarray:
    """Validate 4x4 world-to-camera matrix is finite, rigid (orthonormal R, det(R)=+1), and [0,0,0,1] bottom row."""
    if not isinstance(mat, np.ndarray) or mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"View '{view_id}' world_to_camera_matrix must be a finite 4x4 array.")

    bottom = mat[3, :]
    if not np.allclose(bottom, np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6):
        raise ValueError(f"View '{view_id}' world_to_camera_matrix bottom row must be [0, 0, 0, 1], got {bottom.tolist()}.")

    rot = mat[:3, :3]
    gram_err = float(np.max(np.abs((rot.T @ rot) - np.eye(3))))
    det = float(np.linalg.det(rot))
    if gram_err > ortho_tol or not math.isclose(det, 1.0, abs_tol=ortho_tol):
        raise ValueError(
            f"View '{view_id}' rotation block is not a valid right-handed rotation matrix "
            f"(orthogonality_err={gram_err:.6f}, det={det:.6f})."
        )
    return mat.astype(np.float64)


def parse_camera_spec(view_payload: Dict[str, Any]) -> CameraSpec:
    """Strictly parse camera metadata with no implicit defaults or hidden identity matrices."""
    if not isinstance(view_payload, dict):
        raise ValueError("View payload must be a JSON object.")

    view_id = view_payload.get("view_id")
    if not isinstance(view_id, str) or not view_id.strip():
        raise ValueError("Missing or invalid 'view_id'.")
    view_id = view_id.strip()

    cam = view_payload.get("camera")
    if not isinstance(cam, dict):
        raise ValueError(f"View '{view_id}' missing required 'camera' object.")

    proj_type = cam.get("projection_type")
    if proj_type != "perspective":
        raise ValueError(f"View '{view_id}' requires projection_type='perspective', got {proj_type!r}.")

    wh_raw = cam.get("image_size_wh")
    if not isinstance(wh_raw, list) or len(wh_raw) != 2 or not (_is_finite_num(wh_raw[0]) and _is_finite_num(wh_raw[1])):
        raise ValueError(f"View '{view_id}' missing valid 'image_size_wh' [width, height].")
    w, h = int(wh_raw[0]), int(wh_raw[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"View '{view_id}' image_size_wh must be positive, got ({w}, {h}).")

    intr = cam.get("intrinsics")
    if not isinstance(intr, dict):
        raise ValueError(f"View '{view_id}' missing required 'intrinsics' object.")
    for k in ("fx", "fy", "cx", "cy"):
        if not _is_finite_num(intr.get(k)):
            raise ValueError(f"View '{view_id}' intrinsics.{k} must be a finite number.")
    fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"View '{view_id}' focal lengths fx and fy must be > 0.")

    if "world_to_camera_matrix" not in cam:
        raise ValueError(f"View '{view_id}' missing required 'world_to_camera_matrix'.")
    w2c = validate_rigid_w2c_matrix(np.asarray(cam["world_to_camera_matrix"], dtype=np.float64), view_id)

    coord = cam.get("coordinate_system")
    if not isinstance(coord, dict):
        raise ValueError(f"View '{view_id}' missing required 'coordinate_system' object.")
    if coord.get("world_units") != "centimeters":
        raise ValueError(f"View '{view_id}' requires coordinate_system.world_units='centimeters'.")
    if coord.get("camera_forward_axis") != "+Z" or coord.get("handedness") != "right_handed_cv":
        raise ValueError(f"View '{view_id}' requires camera_forward_axis='+Z' and handedness='right_handed_cv'.")

    pix = cam.get("pixel_coordinates")
    if not isinstance(pix, dict):
        raise ValueError(f"View '{view_id}' missing required 'pixel_coordinates' object.")
    origin = pix.get("origin")
    if origin != "top_left":
        raise ValueError(f"View '{view_id}' requires pixel_coordinates.origin='top_left', got {origin!r}.")

    center_mode = pix.get("pixel_center")
    if center_mode == "half_integer_0.5":
        center_offset = 0.5
    elif center_mode == "integer_0.0":
        center_offset = 0.0
    else:
        raise ValueError(
            f"View '{view_id}' requires explicit pixel_coordinates.pixel_center ('half_integer_0.5' or 'integer_0.0'), got {center_mode!r}."
        )

    crop_applied = pix.get("crop_applied")
    if not isinstance(crop_applied, bool):
        raise ValueError(f"View '{view_id}' requires boolean pixel_coordinates.crop_applied.")

    crop_raw = pix.get("crop_rect_xywh")
    if not isinstance(crop_raw, list) or len(crop_raw) != 4 or not all(_is_finite_num(v) for v in crop_raw):
        raise ValueError(f"View '{view_id}' requires pixel_coordinates.crop_rect_xywh [x, y, w, h].")
    crop_rect = (int(crop_raw[0]), int(crop_raw[1]), int(crop_raw[2]), int(crop_raw[3]))
    if crop_rect[2] <= 0 or crop_rect[3] <= 0:
        raise ValueError(f"View '{view_id}' crop_rect_xywh width and height must be positive.")

    res_raw = pix.get("resolution")
    if not isinstance(res_raw, list) or len(res_raw) != 2 or [int(res_raw[0]), int(res_raw[1])] != [w, h]:
        raise ValueError(f"View '{view_id}' pixel_coordinates.resolution must match image_size_wh [{w}, {h}].")

    # Enforce single unambiguous intrinsics convention:
    # Intrinsics (fx, fy, cx, cy) are defined in the pre-crop / pre-resize camera frame of size `resized_from_wh`,
    # and crop + scale to final `image_size_wh` are applied explicitly in project_world_to_pixels().
    orig_wh_raw = pix.get("intrinsics_frame_wh", [w, h])
    if not isinstance(orig_wh_raw, list) or len(orig_wh_raw) != 2 or not (_is_finite_num(orig_wh_raw[0]) and _is_finite_num(orig_wh_raw[1])):
        raise ValueError(f"View '{view_id}' invalid intrinsics_frame_wh.")
    orig_w, orig_h = int(orig_wh_raw[0]), int(orig_wh_raw[1])
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"View '{view_id}' intrinsics_frame_wh must be positive.")

    dist = cam.get("distortion")
    if not isinstance(dist, dict):
        raise ValueError(f"View '{view_id}' missing required 'distortion' object.")
    dist_model = dist.get("model")
    if dist_model != "none":
        raise ValueError(f"View '{view_id}' unsupported distortion.model={dist_model!r} in v1.0.")
    coeffs_raw = dist.get("coeffs", [])
    if not isinstance(coeffs_raw, list) or not all(_is_finite_num(c) for c in coeffs_raw):
        raise ValueError(f"View '{view_id}' distortion.coeffs must be a list of finite numbers.")

    return CameraSpec(
        view_id=view_id,
        projection_type=proj_type,
        image_size_wh=(w, h),
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        world_to_camera_4x4=w2c,
        pixel_origin=origin,
        pixel_center_offset=center_offset,
        crop_applied=crop_applied,
        crop_rect_xywh=crop_rect,
        resized_from_wh=(orig_w, orig_h),
        distortion_model=dist_model,
        distortion_coeffs=tuple(float(c) for c in coeffs_raw),
    )


def world_to_camera_points(points_world_cm: np.ndarray, w2c_4x4: np.ndarray) -> np.ndarray:
    """Transform (N, 3) world points in cm to (N, 3) CV camera coordinates using column vectors."""
    pts = np.asarray(points_world_cm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError("points_world_cm must be a finite array of shape (N, 3).")
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    homog = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])  # (N, 4)
    cam_h = (w2c_4x4 @ homog.T).T  # (N, 4)
    return cam_h[:, :3]


def project_world_to_pixels(
    points_world_cm: np.ndarray,
    spec: CameraSpec,
    min_depth_z_cm: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) world points to final pixel (u, v), camera z, and valid-depth boolean mask.

    Points with z_cam <= min_depth_z_cm are marked `valid_depth = False` and assigned NaN coordinates
    so they cannot be treated as valid perspective projections.
    """
    x_cam = world_to_camera_points(points_world_cm, spec.world_to_camera_4x4)
    n = x_cam.shape[0]
    if n == 0:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=bool),
        )

    z = x_cam[:, 2]
    valid_depth = np.isfinite(z) & (z > float(min_depth_z_cm))

    u_final = np.full(n, np.nan, dtype=np.float64)
    v_final = np.full(n, np.nan, dtype=np.float64)

    if np.any(valid_depth):
        xv = x_cam[valid_depth]
        zv = z[valid_depth]
        u_base = spec.fx * (xv[:, 0] / zv) + spec.cx + spec.pixel_center_offset
        v_base = spec.fy * (xv[:, 1] / zv) + spec.cy + spec.pixel_center_offset

        if spec.crop_applied:
            cx0, cy0, cw, ch = spec.crop_rect_xywh
            u_cropped = u_base - float(cx0)
            v_cropped = v_base - float(cy0)
            scale_x = float(spec.image_size_wh[0]) / float(cw)
            scale_y = float(spec.image_size_wh[1]) / float(ch)
            u_final[valid_depth] = u_cropped * scale_x
            v_final[valid_depth] = v_cropped * scale_y
        else:
            scale_x = float(spec.image_size_wh[0]) / float(spec.resized_from_wh[0])
            scale_y = float(spec.image_size_wh[1]) / float(spec.resized_from_wh[1])
            u_final[valid_depth] = u_base * scale_x
            v_final[valid_depth] = v_base * scale_y

    return np.column_stack([u_final, v_final]), z, valid_depth


def verify_gate2_projection(
    points_world_cm: np.ndarray,
    rendered_pixels_uv: np.ndarray,
    spec: CameraSpec,
) -> Dict[str, Any]:
    """Gate 2 numerical test comparing projected pixels against rendered UE5 marker coordinates."""
    proj_uv, z_cam, valid_depth = project_world_to_pixels(points_world_cm, spec)
    obs_uv = np.asarray(rendered_pixels_uv, dtype=np.float64)
    if obs_uv.shape != proj_uv.shape or proj_uv.shape[0] == 0:
        raise ValueError("Shape mismatch or empty inputs for Gate 2 projection verification.")
    if not np.all(valid_depth):
        bad_idx = np.where(~valid_depth)[0].tolist()
        raise ValueError(f"Gate 2 points at indices {bad_idx} have invalid depth z_cam <= 0.")

    diffs = proj_uv - obs_uv
    errs = np.linalg.norm(diffs, axis=1)
    return {
        "view_id": spec.view_id,
        "marker_count": int(errs.shape[0]),
        "max_error_px": round(float(np.max(errs)), 5),
        "rms_error_px": round(float(np.sqrt(np.mean(errs ** 2))), 5),
    }