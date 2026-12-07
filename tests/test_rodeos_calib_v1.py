import math
import numpy as np
import pytest

from rodeos_calib.camera import CameraSpec, parse_camera_spec, project_world_to_pixels, verify_gate2_projection
from rodeos_calib.optimizer import (
    OptimizationConstraints,
    ViewObservation2D,
    classify_observability_from_data,
    optimize_marker_delta_3d,
    compute_pairwise_ray_angles_deg,
)
from rodeos_calib.validator import canonical_configuration_hash, validate_correction_proposal


def _make_camera(view_id: str, fx: float, fy: float, cx: float, cy: float, pos_xyz: list[float], target_xyz: list[float]) -> CameraSpec:
    pos = np.array(pos_xyz, dtype=np.float64)
    tgt = np.array(target_xyz, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= np.linalg.norm(z_axis)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(z_axis, up_hint)) > 0.99:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up_hint, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    R = np.vstack([x_axis, y_axis, z_axis])  # world -> cam rotation
    t = -R @ pos
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t

    payload = {
        "view_id": view_id,
        "camera": {
            "projection_type": "perspective",
            "image_size_wh": [1280, 720],
            "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "world_to_camera_matrix": w2c.tolist(),
            "coordinate_system": {
                "world_units": "centimeters",
                "camera_forward_axis": "+Z",
                "handedness": "right_handed_cv",
            },
            "pixel_coordinates": {
                "origin": "top_left",
                "pixel_center": "half_integer_0.5",
                "crop_applied": False,
                "crop_rect_xywh": [0, 0, 1280, 720],
                "resolution": [1280, 720],
                "intrinsics_frame_wh": [1280, 720],
            },
            "distortion": {"model": "none", "coeffs": []},
        },
    }
    return parse_camera_spec(payload)


def test_projection_rejects_behind_camera_and_passes_gate2():
    cam = _make_camera("cam_front", 900.0, 900.0, 639.5, 359.5, [0.0, -50.0, 5.0], [0.0, 0.0, 5.0])
    pts = np.array([[0.0, 0.0, 5.0], [2.0, 1.0, 5.0], [0.0, -60.0, 5.0]], dtype=np.float64)
    uv, z, valid = project_world_to_pixels(pts, cam)
    assert valid.tolist() == [True, True, False]
    assert np.isnan(uv[2]).all()
    assert z[2] < 0.0

    res = verify_gate2_projection(pts[:2], uv[:2], cam)
    assert res["max_error_px"] < 1e-6
    assert res["rms_error_px"] < 1e-6


def test_observability_not_fooled_by_strong_prior():
    # Single view cannot observe depth in 3D even with a very tight prior
    cam = _make_camera("v0", 900.0, 900.0, 639.5, 359.5, [0.0, -50.0, 0.0], [0.0, 0.0, 0.0])
    x0 = np.array([0.0, 0.0, 0.0])
    gt_target = np.array([0.0, 0.0, 0.8])
    obs_uv, _, _ = project_world_to_pixels(gt_target.reshape(1, 3), cam)
    ray = (gt_target - np.array([0.0, -50.0, 0.0]))
    ray /= np.linalg.norm(ray)

    tight_prior = np.diag([1e-4, 1e-4, 1e-4])
    out = optimize_marker_delta_3d(
        x_init_world_cm=x0,
        observations=[ViewObservation2D("v0", cam, obs_uv[0], np.eye(2), ray)],
        sigma_prior_3x3=tight_prior,
    )
    assert out["observability"]["identifiability_flag"] == "underconstrained_single_view"


def test_synthetic_3d_perturbation_recovery_multiview():
    cams = [
        _make_camera("v0", 900.0, 900.0, 639.5, 359.5, [0.0, -50.0, 0.0], [0.0, 0.0, 0.0]),
        _make_camera("v1", 900.0, 900.0, 639.5, 359.5, [50.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        _make_camera("v2", 900.0, 900.0, 639.5, 359.5, [0.0, 0.0, 50.0], [0.0, 0.0, 0.0]),
    ]
    cam_pos = [
        np.array([0.0, -50.0, 0.0]),
        np.array([50.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 50.0]),
    ]
    x_init = np.array([0.0, 0.0, 0.0])
    true_delta = np.array([0.45, -0.30, 0.25])
    true_world = x_init + true_delta

    obs_list = []
    for c, p in zip(cams, cam_pos):
        uv, _, _ = project_world_to_pixels(true_world.reshape(1, 3), c)
        ray = (true_world - p)
        ray /= np.linalg.norm(ray)
        obs_list.append(ViewObservation2D(c.view_id, c, uv[0], np.eye(2) * 0.25, ray))

    res = optimize_marker_delta_3d(
        x_init_world_cm=x_init,
        observations=obs_list,
        sigma_prior_3x3=np.eye(3) * 10.0,
        constraints=OptimizationConstraints(max_step_cm=2.0),
    )
    rec_err_cm = float(np.linalg.norm(res["delta_world_cm"] - true_delta))
    assert rec_err_cm < 0.02
    assert res["observability"]["identifiability_flag"] == "potentially_well_constrained"


def test_validator_rejects_stale_hash_and_keeps_idempotency_on_reject():
    markers = [
        {
            "marker_id": f"marker_{i:02d}",
            "assigned_bone": "Spine_01",
            "local_frame": "assigned_bone_local",
            "assigned_bone_local": {"position_cm": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
        }
        for i in range(33)
    ]
    cfg = {
        "genome_id": "g_01",
        "calibration_id": "cal_01",
        "reference_pose_id": "pose_bind",
        "rig": {"actor_name": "New_Posable_Rat", "mesh_component": "RatMesh", "rig_asset_version": "1.0.0", "bone_count": 129},
        "coordinate_convention": {"local_frame_convention": "assigned_bone_local"},
        "markers": markers,
    }
    h = canonical_configuration_hash(cfg)
    used_keys: set[str] = set()

    bad_proposal = {
        "proposal_id": "p_1",
        "capture_bundle_id": "b_1",
        "genome_id": "g_01",
        "calibration_id": "cal_01",
        "rig_asset_version": "1.0.0",
        "base_configuration_hash": "sha256:stale",
        "target_configuration_hash": h,
        "idempotency_key": "idem_1",
        "status": "proposed",
        "corrections": [
            {
                "marker_id": f"marker_{i:02d}",
                "assigned_bone": "Spine_01",
                "local_frame": "assigned_bone_local",
                "proposed_assigned_bone_local": {"position_cm": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
                "proposed_delta_world_cm": [0.0, 0.0, 0.0],
            }
            for i in range(33)
        ],
    }
    ok, errs, _, _ = validate_correction_proposal(bad_proposal, cfg, {"Spine_01"}, max_step_cm=1.0, seen_idempotency_keys=used_keys)
    assert not ok
    assert any("base_configuration_hash" in e for e in errs)
    assert "idem_1" not in used_keys


def test_pairwise_ray_angles():
    r1 = np.array([1.0, 0.0, 0.0])
    r2 = np.array([0.0, 1.0, 0.0])
    angles = compute_pairwise_ray_angles_deg([r1, r2])
    assert len(angles) == 1
    assert math.isclose(angles[0], 90.0, rel_tol=1e-6)