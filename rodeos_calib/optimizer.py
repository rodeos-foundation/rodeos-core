from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from .camera import CameraSpec, project_world_to_pixels


@dataclass(frozen=True)
class ViewObservation2D:
    view_id: str
    camera: CameraSpec
    observed_uv: np.ndarray        # shape (2,), pixels
    sigma_2d_2x2: np.ndarray       # shape (2, 2), px^2 covariance
    ray_dir_world: np.ndarray      # shape (3,), unit ray from camera center through observed pixel in world frame


@dataclass(frozen=True)
class OptimizationConstraints:
    max_step_cm: float = 2.0
    per_axis_bounds_cm: Optional[Tuple[np.ndarray, np.ndarray]] = None  # (lb_3, ub_3)
    region_max_step_cm: Optional[float] = None
    huber_delta_mahalanobis: float = 1.345


def validate_spd_matrix(mat: Any, dim: int, name: str, tol: float = 1e-9) -> np.ndarray:
    """Validate finite, symmetric, positive-definite matrix of shape (dim, dim)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (dim, dim) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite ({dim}, {dim}) matrix.")
    sym_err = float(np.max(np.abs(arr - arr.T)))
    if sym_err > 1e-7:
        raise ValueError(f"{name} must be symmetric (max asymmetry={sym_err:.3e}).")
    sym = 0.5 * (arr + arr.T)
    eigvals = np.linalg.eigvalsh(sym)
    if float(np.min(eigvals)) <= tol:
        raise ValueError(f"{name} is not positive definite (min eigenvalue={float(np.min(eigvals)):.3e}).")
    return sym


def _huber_weight_and_loss(d: float, delta: float) -> Tuple[float, float]:
    """Compute scalar Huber loss rho(d) and residual multiplier sqrt(psi(d)/d) on Mahalanobis norm d >= 0."""
    if d <= delta:
        loss = 0.5 * d * d
        weight = 1.0
    else:
        loss = delta * (d - 0.5 * delta)
        weight = math.sqrt(delta / max(d, 1e-12))
    return loss, weight


def compute_pairwise_ray_angles_deg(ray_dirs: List[np.ndarray]) -> List[float]:
    """Compute all pairwise angles in degrees between unit viewing rays."""
    angles: List[float] = []
    n = len(ray_dirs)
    for i in range(n):
        u = np.asarray(ray_dirs[i], dtype=np.float64)
        nu = float(np.linalg.norm(u))
        if nu <= 1e-12:
            continue
        u = u / nu
        for j in range(i + 1, n):
            v = np.asarray(ray_dirs[j], dtype=np.float64)
            nv = float(np.linalg.norm(v))
            if nv <= 1e-12:
                continue
            v = v / nv
            cos_theta = float(np.clip(np.dot(u, v), -1.0, 1.0))
            angles.append(math.degrees(math.acos(cos_theta)))
    return angles


def classify_observability_from_data(
    ray_dirs_world: List[np.ndarray],
    data_jacobian_3cols: np.ndarray,
    data_sigma_3x3: Optional[np.ndarray],
    min_pair_angle_deg: float = 15.0,
    max_cond_number: float = 100.0,
    max_data_uncertainty_cm: float = 0.25,
) -> Dict[str, Any]:
    """Assess 3D measurement observability strictly from data-only rays, Jacobian, and data covariance.

    Prior regularization is deliberately excluded so priors never manufacture observational evidence.
    """
    n_obs = len(ray_dirs_world)
    angles_deg = compute_pairwise_ray_angles_deg(ray_dirs_world)
    max_angle = max(angles_deg) if angles_deg else 0.0
    min_angle = min(angles_deg) if angles_deg else 0.0

    J_data = np.asarray(data_jacobian_3cols, dtype=np.float64).reshape(-1, 3)
    svals = np.linalg.svd(J_data, compute_uv=False) if J_data.size > 0 else np.zeros((0,), dtype=np.float64)
    rank = int(np.sum(svals > 1e-6))
    if svals.size >= 3 and svals[-1] > 1e-12:
        cond_num = float(svals[0] / svals[-1])
    else:
        cond_num = float("inf")

    if data_sigma_3x3 is not None and np.isfinite(data_sigma_3x3).all():
        data_unc_cm = float(math.sqrt(max(float(np.trace(data_sigma_3x3)), 0.0)))
    else:
        data_unc_cm = float("inf")

    if n_obs == 0:
        flag = "unobserved"
    elif n_obs == 1:
        flag = "underconstrained_single_view"
    elif (
        rank < 3
        or not math.isfinite(cond_num)
        or cond_num > max_cond_number
        or max_angle < min_pair_angle_deg
        or not math.isfinite(data_unc_cm)
        or data_unc_cm > max_data_uncertainty_cm
    ):
        flag = "underconstrained_geometry"
    else:
        flag = "potentially_well_constrained"

    return {
        "identifiability_flag": flag,
        "valid_observation_count": n_obs,
        "pairwise_ray_angles_deg": [round(a, 3) for a in angles_deg],
        "max_ray_angle_deg": round(max_angle, 3),
        "min_ray_angle_deg": round(min_angle, 3),
        "data_jacobian_rank": rank,
        "data_condition_number": round(cond_num, 4) if math.isfinite(cond_num) else None,
        "data_only_uncertainty_cm": round(data_unc_cm, 5) if math.isfinite(data_unc_cm) else None,
    }


def _numerical_data_jacobian(
    x0: np.ndarray,
    delta_x: np.ndarray,
    valid_obs: List[Tuple[ViewObservation2D, np.ndarray]],
    huber_delta: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute Jacobian of whitened data-only residuals with respect to delta_x (3 columns)."""
    def eval_data_res(dx: np.ndarray) -> np.ndarray:
        rows: List[np.ndarray] = []
        cand = (x0 + dx).reshape(1, 3)
        for obs, chol_w in valid_obs:
            proj_uv, _, valid = project_world_to_pixels(cand, obs.camera)
            if not bool(valid[0]):
                rows.append(np.zeros(2, dtype=np.float64))
                continue
            r = proj_uv[0] - obs.observed_uv
            # W = L @ L.T; for r^T W r = ||L.T @ r||^2, whitened residual is L.T @ r
            w_r = chol_w.T @ r
            d = float(np.linalg.norm(w_r))
            _, mult = _huber_weight_and_loss(d, huber_delta)
            rows.append(mult * w_r)
        return np.concatenate(rows, axis=0) if rows else np.zeros((0,), dtype=np.float64)

    f0 = eval_data_res(delta_x)
    jac = np.zeros((f0.shape[0], 3), dtype=np.float64)
    for k in range(3):
        step = np.zeros(3, dtype=np.float64)
        step[k] = eps
        jac[:, k] = (eval_data_res(delta_x + step) - f0) / eps
    return jac


def optimize_marker_delta_3d(
    x_init_world_cm: np.ndarray,
    observations: List[ViewObservation2D],
    sigma_prior_3x3: np.ndarray,
    constraints: Optional[OptimizationConstraints] = None,
    joint_coupling_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """Solve covariance-weighted Huber + prior least squares for a single marker's 3D offset delta_X (cm).

    Designed so `joint_coupling_hook` can later inject bone/region/symmetry terms without changing the signature.
    """
    _ = joint_coupling_hook  # Reserved for future joint multi-marker / anatomical coupling
    cfg = constraints or OptimizationConstraints()
    if not math.isfinite(cfg.max_step_cm) or cfg.max_step_cm <= 0.0:
        raise ValueError("constraints.max_step_cm must be a positive finite number.")
    if not math.isfinite(cfg.huber_delta_mahalanobis) or cfg.huber_delta_mahalanobis <= 0.0:
        raise ValueError("constraints.huber_delta_mahalanobis must be a positive finite number.")

    x0 = np.asarray(x_init_world_cm, dtype=np.float64)
    if x0.shape != (3,) or not np.isfinite(x0).all():
        raise ValueError("x_init_world_cm must be a finite 3-element vector.")

    prior_cov = validate_spd_matrix(sigma_prior_3x3, 3, "sigma_prior_3x3")
    prior_prec = np.linalg.inv(prior_cov)
    chol_prior = np.linalg.cholesky(prior_prec)  # prior_prec = L @ L.T -> prior whitened = L.T @ dx

    effective_cap = cfg.max_step_cm
    if cfg.region_max_step_cm is not None:
        if not math.isfinite(cfg.region_max_step_cm) or cfg.region_max_step_cm <= 0.0:
            raise ValueError("constraints.region_max_step_cm must be positive and finite.")
        effective_cap = min(effective_cap, float(cfg.region_max_step_cm))

    lb = np.full(3, -effective_cap, dtype=np.float64)
    ub = np.full(3, effective_cap, dtype=np.float64)
    if cfg.per_axis_bounds_cm is not None:
        p_lb = np.asarray(cfg.per_axis_bounds_cm[0], dtype=np.float64)
        p_ub = np.asarray(cfg.per_axis_bounds_cm[1], dtype=np.float64)
        if p_lb.shape != (3,) or p_ub.shape != (3,) or not (np.isfinite(p_lb).all() and np.isfinite(p_ub).all()):
            raise ValueError("per_axis_bounds_cm must contain finite (3,) lower and upper arrays.")
        if np.any(p_lb > p_ub):
            raise ValueError("per_axis_bounds_cm lower bound exceeds upper bound.")
        lb = np.maximum(lb, p_lb)
        ub = np.minimum(ub, p_ub)

    valid_obs: List[Tuple[ViewObservation2D, np.ndarray]] = []
    for obs in observations:
        uv = np.asarray(obs.observed_uv, dtype=np.float64)
        if uv.shape != (2,) or not np.isfinite(uv).all():
            continue
        cov2d = validate_spd_matrix(obs.sigma_2d_2x2, 2, f"sigma_2d_2x2[{obs.view_id}]")
        prec2d = np.linalg.inv(cov2d)
        chol_w2d = np.linalg.cholesky(prec2d)  # prec2d = L @ L.T -> whitened residual = L.T @ r
        _, _, valid_init = project_world_to_pixels(x0.reshape(1, 3), obs.camera)
        if bool(valid_init[0]):
            valid_obs.append((obs, chol_w2d))

    obs_info = classify_observability_from_data(
        ray_dirs_world=[o.ray_dir_world for o, _ in valid_obs],
        data_jacobian_3cols=_numerical_data_jacobian(x0, np.zeros(3), valid_obs, cfg.huber_delta_mahalanobis),
        data_sigma_3x3=None,
    )

    if not valid_obs:
        return {
            "delta_world_cm": np.zeros(3, dtype=np.float64),
            "corrected_world_cm": x0.copy(),
            "correction_magnitude_cm": 0.0,
            "posterior_uncertainty_cm": float(math.sqrt(max(float(np.trace(prior_cov)), 0.0))),
            "observability": obs_info,
        }

    def combined_residuals(dx: np.ndarray) -> np.ndarray:
        parts: List[np.ndarray] = []
        cand = (x0 + dx).reshape(1, 3)
        for obs, chol_w in valid_obs:
            proj_uv, _, valid = project_world_to_pixels(cand, obs.camera)
            if not bool(valid[0]):
                parts.append(np.array([1e4, 1e4], dtype=np.float64))
                continue
            r = proj_uv[0] - obs.observed_uv
            whitened_r = chol_w.T @ r
            d = float(np.linalg.norm(whitened_r))
            _, mult = _huber_weight_and_loss(d, cfg.huber_delta_mahalanobis)
            parts.append(mult * whitened_r)
        # Prior term: dx^T @ prior_prec @ dx = ||L_prior.T @ dx||^2
        parts.append(chol_prior.T @ dx)
        return np.concatenate(parts, axis=0)

    sol = least_squares(
        combined_residuals,
        x0=np.zeros(3, dtype=np.float64),
        bounds=(lb, ub),
        method="trf",
    )

    delta_opt = sol.x.copy()
    norm_opt = float(np.linalg.norm(delta_opt))
    if norm_opt > effective_cap:
        delta_opt = delta_opt * (effective_cap / norm_opt)
        norm_opt = float(np.linalg.norm(delta_opt))

    # Data-only Jacobian and data-only covariance at optimized delta_opt
    J_data = _numerical_data_jacobian(x0, delta_opt, valid_obs, cfg.huber_delta_mahalanobis)
    info_data = J_data.T @ J_data
    svals_data = np.linalg.svd(J_data, compute_uv=False)
    rank_data = int(np.sum(svals_data > 1e-6))
    cond_data = float(svals_data[0] / svals_data[-1]) if (svals_data.size >= 3 and svals_data[-1] > 1e-12) else float("inf")

    if rank_data == 3 and np.linalg.cond(info_data) < 1e12:
        data_cov_3x3: Optional[np.ndarray] = np.linalg.inv(info_data)
        data_unc_cm = float(math.sqrt(max(float(np.trace(data_cov_3x3)), 0.0)))
    else:
        data_cov_3x3 = None
        data_unc_cm = float("inf")

    # Posterior covariance combines data Fisher information + prior precision
    post_info = info_data + prior_prec
    post_cov_3x3 = np.linalg.inv(post_info + 1e-12 * np.eye(3))
    post_unc_cm = float(math.sqrt(max(float(np.trace(post_cov_3x3)), 0.0)))

    obs_final = classify_observability_from_data(
        ray_dirs_world=[o.ray_dir_world for o, _ in valid_obs],
        data_jacobian_3cols=J_data,
        data_sigma_3x3=data_cov_3x3,
        min_pair_angle_deg=15.0,
        max_cond_number=100.0,
        max_data_uncertainty_cm=0.25,
    )
    obs_final["data_jacobian_rank"] = rank_data
    obs_final["data_condition_number"] = round(cond_data, 4) if math.isfinite(cond_data) else None
    obs_final["data_only_uncertainty_cm"] = round(data_unc_cm, 5) if math.isfinite(data_unc_cm) else None

    return {
        "delta_world_cm": delta_opt,
        "corrected_world_cm": x0 + delta_opt,
        "correction_magnitude_cm": norm_opt,
        "posterior_uncertainty_cm": round(post_unc_cm, 5),
        "observability": obs_final,
    }