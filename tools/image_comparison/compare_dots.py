#!/usr/bin/env python3
"""RodeOS image and landmark comparison engine (Python 3.10+).

Evaluates comparison captures against a reference capture using a RodeOS-approved
marker configuration (defaulting to predefined marker_00..marker_32) as an immutable input.
Separates:
- Manifest presence vs. visual green-dot confirmation vs. unassigned visual detections
- `manifest_xy`, `detected_xy`, and `aligned_xy` coordinate sets
- Named identity matching vs. positional error across all common IDs (including > tolerance)
- `named_calibration` vs. `anonymous_visual` vs. `identity_mode_mismatch`
- Explicit statuses: `completed`, `partial`, `unregistered`, `invalid_input`, and `internal_error`
- Heuristic fallback segmentation/registration vs. optional ground-truth inputs
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.metrics import structural_similarity as ssim

RODEOS_MARKER_IDS: Tuple[str, ...] = tuple(f"marker_{i:02d}" for i in range(33))
RODEOS_MARKER_SET = set(RODEOS_MARKER_IDS)
SUPPORTED_SCHEMA_VERSIONS = {"1.0"}

MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 16384


class RodeOSConfigAuthority(Protocol):
    """Authoritative RodeOS registry interface for retrieving & verifying approved configs."""

    def get_approved_record(self, config_id: str) -> Optional[Dict[str, Any]]:
        """Return RodeOS's canonical record for `config_id`, or None if unknown."""
        ...


@dataclass
class LandmarkObservation:
    id: str
    x: float
    y: float
    area: float = 0.0
    circularity: float = 1.0
    confidence: float = 1.0
    named: bool = True
    low_confidence: bool = False
    classification: str = "named_landmark"  # named_landmark | unassigned_visual_detection
    manifest_landmark_present: bool = False
    visual_marker_confirmed: bool = False
    in_bounds: bool = True
    manifest_xy: Optional[List[float]] = None
    detected_xy: Optional[List[float]] = None
    aligned_xy: Optional[List[float]] = None


@dataclass
class ApprovedConfigResult:
    valid: bool
    expected_ids: List[str]
    metadata: Dict[str, Any]
    errors: List[str]


@dataclass
class ManifestParseResult:
    supplied: bool
    valid: bool
    empty: bool
    observations: List[LandmarkObservation]
    out_of_bounds_observations: List[LandmarkObservation]
    expected_ids: List[str]
    errors: List[str]
    warnings: List[str]


@dataclass
class SegmentationResult:
    reliable: bool
    heuristic_confidence_pct: float
    mask: np.ndarray
    bbox_xywh: Tuple[int, int, int, int]
    component_count: int
    diagnostics: Dict[str, Any]
    warnings: List[str]


@dataclass
class RegistrationResult:
    reliable: bool
    heuristic_confidence_pct: float
    method: str
    scale: Optional[float]
    rotation_deg: Optional[float]
    translation_px: Optional[List[float]]
    matrix_2x3: Optional[np.ndarray]
    diagnostics: Dict[str, Any]
    warnings: List[str]


# ---------------------------------------------------------------------------
# 1. Image loading, RodeOS-authenticated config verification, & manifest validation
# ---------------------------------------------------------------------------

def validate_image_array(img: Optional[np.ndarray], label: str) -> Tuple[bool, List[str]]:
    """Validate image shape, bit depth, dimensions, and finite values."""
    errors: List[str] = []
    if img is None or not isinstance(img, np.ndarray) or img.size == 0:
        return False, [f"{label} image could not be decoded or is empty."]
    if img.dtype != np.uint8:
        return False, [f"{label} image has unsupported bit depth/dtype '{img.dtype}' (expected uint8)."]
    if img.ndim not in (2, 3):
        return False, [f"{label} image has unsupported rank {img.ndim}."]
    h, w = img.shape[:2]
    if h < MIN_IMAGE_DIM or w < MIN_IMAGE_DIM:
        errors.append(f"{label} image dimensions ({w}x{h}) are smaller than {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}.")
    if h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM:
        errors.append(f"{label} image dimensions ({w}x{h}) exceed {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}.")
    if not np.isfinite(img).all():
        errors.append(f"{label} image contains non-finite values.")
    return len(errors) == 0, errors


def _to_uint8_bgr(raw: np.ndarray) -> np.ndarray:
    """Convert validated uint8 grayscale/BGRA/BGR array to 3-channel uint8 BGR."""
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.ndim == 3 and raw.shape[2] == 4:
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    if raw.ndim == 3 and raw.shape[2] == 3:
        return raw
    raise ValueError(f"Unsupported channel shape: {raw.shape}")


def load_image(path: str | Path, label: str = "input") -> Tuple[Optional[np.ndarray], List[str]]:
    """Load PNG or JPG image and return validated uint8 BGR array or explicit errors."""
    p = Path(path)
    if not p.exists():
        return None, [f"{label} image not found: {p}"]
    try:
        raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    except Exception as exc:
        return None, [f"OpenCV error reading {label} image {p}: {exc}"]

    ok, errs = validate_image_array(raw, label)
    if not ok or raw is None:
        return None, errs

    try:
        bgr = _to_uint8_bgr(raw)
    except Exception as exc:
        return None, [f"Failed converting {label} image {p} to BGR: {exc}"]

    return bgr, []


def _strict_id_string(val: Any, context: str) -> Tuple[Optional[str], Optional[str]]:
    """Require a non-empty string ID without silently coercing arbitrary objects."""
    if not isinstance(val, str):
        return None, f"{context} ID must be a string, got {type(val).__name__}."
    cleaned = val.strip()
    if not cleaned:
        return None, f"{context} ID must be non-empty."
    return cleaned, None


def _strict_finite_float(
    val: Any,
    field: str,
    context: str,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Parse a finite float and reject booleans, NaN, Inf, and out-of-range values."""
    if isinstance(val, bool) or val is None:
        return None, f"{context} field '{field}' is invalid."
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None, f"{context} field '{field}' is not a valid number."
    if not math.isfinite(num):
        return None, f"{context} field '{field}' must be finite."
    if min_val is not None and num < min_val:
        return None, f"{context} field '{field}' ({num}) must be >= {min_val}."
    if max_val is not None and num > max_val:
        return None, f"{context} field '{field}' ({num}) must be <= {max_val}."
    return num, None


def compute_canonical_config_hash(
    schema_version: str,
    config_id: str,
    approved_marker_ids: Sequence[str],
) -> str:
    """Compute SHA-256 over canonical approved configuration fields."""
    canonical_payload = json.dumps(
        {
            "schema_version": schema_version,
            "config_id": config_id,
            "approved_marker_ids": list(approved_marker_ids),
        },
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical_payload).hexdigest()


def compute_rodeos_approval_signature(
    schema_version: str,
    config_id: str,
    approved_marker_ids: Sequence[str],
    signing_secret: str,
) -> str:
    """Compute HMAC-SHA256 approval signature using RodeOS's signing secret."""
    canonical_hash = compute_canonical_config_hash(schema_version, config_id, approved_marker_ids)
    return hmac.new(signing_secret.encode("utf-8"), canonical_hash.encode("utf-8"), hashlib.sha256).hexdigest()


def load_approved_marker_config(
    config_path: Optional[str | Path],
    config_authority: Optional[RodeOSConfigAuthority] = None,
    signing_secret: Optional[str] = None,
) -> ApprovedConfigResult:
    """Load and authenticate a RodeOS-approved marker configuration artifact.

    When `config_path` is omitted, returns the predefined RodeOS marker set
    (explicitly marked as a predefined default, NOT a live RodeOS approval event).
    When `config_path` is supplied:
      - Enforces supported `schema_version` (`1.0`), non-empty `config_id`, and `status == "approved"`.
      - If `config_authority` is provided, retrieves the immutable RodeOS record by `config_id`
        and verifies identity, approval status, and marker set against RodeOS.
      - Verifies `config_hash` when present, and if `signing_secret` is provided, requires and
        verifies `rodeos_signature` (HMAC-SHA256) to authenticate RodeOS approval.
    """
    if config_path is None:
        return ApprovedConfigResult(
            valid=True,
            expected_ids=list(RODEOS_MARKER_IDS),
            metadata={
                "source": "predefined_rodeos_default",
                "live_approval": False,
                "status": "predefined_default",
                "marker_count": len(RODEOS_MARKER_IDS),
            },
            errors=[],
        )

    p = Path(config_path)
    if not p.exists():
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={},
            errors=[f"Approved marker configuration not found: {p}"],
        )

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={},
            errors=[f"Failed to parse approved marker configuration {p}: {exc}"],
        )

    if not isinstance(data, dict):
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={},
            errors=[f"Approved marker configuration {p} must be a JSON object."],
        )

    schema_version_raw = data.get("schema_version")
    if not isinstance(schema_version_raw, str) or schema_version_raw.strip() not in SUPPORTED_SCHEMA_VERSIONS:
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={},
            errors=[
                f"Unsupported or missing 'schema_version' ({schema_version_raw!r}) in {p}; supported={sorted(SUPPORTED_SCHEMA_VERSIONS)}."
            ],
        )
    schema_version = schema_version_raw.strip()

    config_id, cfg_id_err = _strict_id_string(data.get("config_id"), f"Approved config {p}")
    if cfg_id_err or config_id is None:
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={},
            errors=[cfg_id_err or f"Approved config {p} missing valid 'config_id'."],
        )

    status_val = data.get("status")
    if not isinstance(status_val, str) or status_val.strip().lower() != "approved":
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={"schema_version": schema_version, "config_id": config_id, "status": status_val, "live_approval": False},
            errors=[
                f"Configuration '{config_id}' in {p} is not approved by RodeOS (status={status_val!r}; expected 'approved')."
            ],
        )

    raw_items = data.get("approved_marker_ids")
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={"schema_version": schema_version, "config_id": config_id, "status": "approved", "live_approval": False},
            errors=[f"Approved marker configuration {p} must provide a non-empty 'approved_marker_ids' list."],
        )

    ids: List[str] = []
    seen = set()
    for idx, item in enumerate(raw_items):
        mid, err = _strict_id_string(item, f"Approved config '{config_id}' entry #{idx}")
        if err or mid is None:
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "approved", "live_approval": False},
                errors=[err or f"Invalid entry at index {idx}."],
            )
        if mid in seen:
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "approved", "live_approval": False},
                errors=[f"Duplicate marker ID '{mid}' in approved configuration {p}."],
            )
        seen.add(mid)
        ids.append(mid)

    allow_custom = False
    if "allow_custom_set" in data:
        if not isinstance(data["allow_custom_set"], bool):
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "approved", "live_approval": False},
                errors=[f"Approved config {p} field 'allow_custom_set' must be boolean."],
            )
        allow_custom = data["allow_custom_set"]

    if not allow_custom and set(ids) != RODEOS_MARKER_SET:
        missing_default = sorted(RODEOS_MARKER_SET - set(ids))
        extra_default = sorted(set(ids) - RODEOS_MARKER_SET)
        return ApprovedConfigResult(
            valid=False,
            expected_ids=[],
            metadata={"schema_version": schema_version, "config_id": config_id, "status": "approved", "live_approval": False},
            errors=[
                f"Approved config '{config_id}' does not match expected RodeOS set (marker_00..marker_32) "
                f"and 'allow_custom_set' is false. Missing={missing_default}, Extra={extra_default}."
            ],
        )

    expected_hash = compute_canonical_config_hash(schema_version, config_id, ids)
    hash_verified = False
    if "config_hash" in data:
        supplied_hash = data.get("config_hash")
        if not isinstance(supplied_hash, str) or not supplied_hash.strip():
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "approved", "live_approval": False},
                errors=[f"Approved config '{config_id}' has non-string or empty 'config_hash'."],
            )
        if not hmac.compare_digest(supplied_hash.strip().lower(), expected_hash.lower()):
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "approved", "live_approval": False},
                errors=[
                    f"Approved config '{config_id}' failed integrity hash verification "
                    f"(expected {expected_hash}, got {supplied_hash.strip().lower()})."
                ],
            )
        hash_verified = True

    authority_verified = False
    if config_authority is not None:
        canonical_rec = config_authority.get_approved_record(config_id)
        if not isinstance(canonical_rec, dict):
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "unverified", "live_approval": False},
                errors=[f"RodeOS authority has no approved record for config_id '{config_id}'."],
            )
        if str(canonical_rec.get("status", "")).strip().lower() != "approved":
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "unapproved", "live_approval": False},
                errors=[f"RodeOS authority record for config_id '{config_id}' is not approved."],
            )
        rec_schema = str(canonical_rec.get("schema_version", schema_version)).strip()
        rec_ids = canonical_rec.get("approved_marker_ids")
        if not isinstance(rec_ids, list) or list(rec_ids) != ids or rec_schema != schema_version:
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "mismatch", "live_approval": False},
                errors=[f"Configuration '{config_id}' does not match canonical RodeOS record."],
            )
        authority_verified = True

    signature_verified = False
    if signing_secret is not None:
        sig = data.get("rodeos_signature")
        if not isinstance(sig, str) or not sig.strip():
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "unsigned", "live_approval": False},
                errors=[f"Approved config '{config_id}' is missing required 'rodeos_signature'."],
            )
        expected_sig = compute_rodeos_approval_signature(schema_version, config_id, ids, signing_secret)
        if not hmac.compare_digest(sig.strip().lower(), expected_sig.lower()):
            return ApprovedConfigResult(
                valid=False,
                expected_ids=[],
                metadata={"schema_version": schema_version, "config_id": config_id, "status": "forged_or_invalid_sig", "live_approval": False},
                errors=[f"Approved config '{config_id}' failed RodeOS approval signature authentication."],
            )
        signature_verified = True

    live_approval_authenticated = bool(authority_verified or signature_verified)

    return ApprovedConfigResult(
        valid=True,
        expected_ids=ids,
        metadata={
            "source": "rodeos_approved_artifact",
            "schema_version": schema_version,
            "config_id": config_id,
            "status": "approved",
            "live_approval": live_approval_authenticated,
            "authority_verified": authority_verified,
            "signature_verified": signature_verified,
            "config_hash": expected_hash,
            "hash_verified": hash_verified,
            "marker_count": len(ids),
        },
        errors=[],
    )


def parse_landmark_manifest(
    manifest_path: Optional[str | Path],
    expected_ids: Sequence[str],
    image_shape_hw: Tuple[int, int],
    label: str = "manifest",
) -> ManifestParseResult:
    """Parse and validate a landmark manifest, separating in-bounds vs out-of-bounds."""
    expected_list = list(expected_ids)
    expected_set = set(expected_list)
    h, w = image_shape_hw

    if manifest_path is None:
        return ManifestParseResult(
            supplied=False,
            valid=True,
            empty=False,
            observations=[],
            out_of_bounds_observations=[],
            expected_ids=expected_list,
            errors=[],
            warnings=[],
        )

    p = Path(manifest_path)
    if not p.exists():
        return ManifestParseResult(
            supplied=True,
            valid=False,
            empty=False,
            observations=[],
            out_of_bounds_observations=[],
            expected_ids=expected_list,
            errors=[f"{label} manifest not found: {p}"],
            warnings=[],
        )

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return ManifestParseResult(
            supplied=True,
            valid=False,
            empty=False,
            observations=[],
            out_of_bounds_observations=[],
            expected_ids=expected_list,
            errors=[f"Failed to parse JSON in {label} manifest {p}: {exc}"],
            warnings=[],
        )

    if isinstance(raw, dict) and isinstance(raw.get("landmarks"), list):
        entries = raw["landmarks"]
    elif isinstance(raw, list):
        entries = raw
    else:
        return ManifestParseResult(
            supplied=True,
            valid=False,
            empty=False,
            observations=[],
            out_of_bounds_observations=[],
            expected_ids=expected_list,
            errors=[f"{label} manifest {p} must be a list or an object with a 'landmarks' list."],
            warnings=[],
        )

    if len(entries) == 0:
        return ManifestParseResult(
            supplied=True,
            valid=True,
            empty=True,
            observations=[],
            out_of_bounds_observations=[],
            expected_ids=expected_list,
            errors=[],
            warnings=[f"{label} manifest '{p.name}' was supplied but is empty."],
        )

    in_bounds_obs: List[LandmarkObservation] = []
    oob_obs: List[LandmarkObservation] = []
    errors: List[str] = []
    warnings: List[str] = []
    seen_ids = set()

    for idx, item in enumerate(entries):
        ctx = f"{label} manifest entry #{idx}"
        if not isinstance(item, dict):
            errors.append(f"{ctx} must be an object.")
            continue

        lm_id, id_err = _strict_id_string(item.get("id"), ctx)
        if id_err or lm_id is None:
            errors.append(id_err or f"{ctx} has invalid ID.")
            continue

        if lm_id in seen_ids:
            errors.append(f"{label} manifest contains duplicate landmark ID '{lm_id}'.")
            continue
        seen_ids.add(lm_id)

        if lm_id not in expected_set:
            errors.append(f"{label} manifest contains landmark ID '{lm_id}' outside approved configuration.")
            continue

        x, x_err = _strict_finite_float(item.get("x"), "x", ctx)
        y, y_err = _strict_finite_float(item.get("y"), "y", ctx)
        if x_err or y_err or x is None or y is None:
            errors.append(x_err or y_err or f"{ctx} has invalid coordinates.")
            continue

        conf, conf_err = _strict_finite_float(item.get("confidence", 1.0), "confidence", ctx, min_val=0.0, max_val=1.0)
        if conf_err or conf is None:
            errors.append(conf_err or f"{ctx} has invalid confidence.")
            continue

        circ, circ_err = _strict_finite_float(item.get("circularity", 1.0), "circularity", ctx, min_val=0.0, max_val=1.0)
        if circ_err or circ is None:
            errors.append(circ_err or f"{ctx} has invalid circularity.")
            continue

        area, area_err = _strict_finite_float(item.get("area", 12.0), "area", ctx, min_val=0.0)
        if area_err or area is None:
            errors.append(area_err or f"{ctx} has invalid area.")
            continue

        low_conf_raw = item.get("low_confidence", conf < 0.5)
        if not isinstance(low_conf_raw, bool):
            errors.append(f"{ctx} field 'low_confidence' must be boolean.")
            continue

        in_bounds = (0.0 <= x < float(w)) and (0.0 <= y < float(h))
        obs = LandmarkObservation(
            id=lm_id,
            x=x,
            y=y,
            area=area,
            circularity=round(circ, 4),
            confidence=round(conf, 4),
            named=True,
            low_confidence=bool(low_conf_raw) or (not in_bounds),
            classification="named_landmark",
            manifest_landmark_present=True,
            visual_marker_confirmed=False,
            in_bounds=in_bounds,
            manifest_xy=[round(x, 3), round(y, 3)],
            detected_xy=None,
            aligned_xy=None,
        )

        if in_bounds:
            in_bounds_obs.append(obs)
        else:
            warnings.append(
                f"{label} manifest landmark '{lm_id}' at ({x:.1f}, {y:.1f}) is outside image bounds ({w}x{h}); excluded from valid detections."
            )
            oob_obs.append(obs)

    return ManifestParseResult(
        supplied=True,
        valid=len(errors) == 0,
        empty=False,
        observations=in_bounds_obs,
        out_of_bounds_observations=oob_obs,
        expected_ids=expected_list,
        errors=errors,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 2. Green-dot detection, global assignment & visual confirmation
# ---------------------------------------------------------------------------

def _max_card_min_dist_assignment(
    ref_pts: np.ndarray,
    comp_pts: np.ndarray,
    tolerance_px: float,
) -> List[Tuple[int, int, float]]:
    """Exact maximum-cardinality, minimum-distance 1-to-1 matching within tolerance_px."""
    n_r = len(ref_pts)
    n_c = len(comp_pts)
    if n_r == 0 or n_c == 0:
        return []

    dists = np.linalg.norm(ref_pts[:, None, :] - comp_pts[None, :, :], axis=2)
    max_valid_matches = float(min(n_r, n_c))
    forbidden_cost = max_valid_matches * (tolerance_px + 2.0) * 100.0
    valid_cost = dists - (tolerance_px + 1.0)
    cost = np.where(dists <= tolerance_px, valid_cost, forbidden_cost)

    r_ind, c_ind = linear_sum_assignment(cost)
    pairs: List[Tuple[int, int, float]] = []
    for ri, ci in zip(r_ind, c_ind):
        d = float(dists[ri, ci])
        if math.isfinite(d) and d <= tolerance_px:
            pairs.append((int(ri), int(ci), d))
    return pairs


def detect_green_dots(
    bgr: np.ndarray,
    hsv_low: Tuple[int, int, int] = (38, 90, 70),
    hsv_high: Tuple[int, int, int] = (88, 255, 255),
    min_area: int = 6,
    max_area: int = 8000,
    min_circularity: float = 0.40,
) -> Tuple[np.ndarray, List[LandmarkObservation]]:
    """Detect green dots in BGR image with deterministic coordinate ordering."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raw_mask = cv2.inRange(
        hsv,
        np.array(hsv_low, dtype=np.uint8),
        np.array(hsv_high, dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    accepted_mask = np.zeros_like(clean_mask)
    raw_candidates: List[Tuple[float, float, float, float, float, bool]] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue

        perim = float(cv2.arcLength(cnt, True))
        circularity = float(np.clip((4.0 * math.pi * area) / (perim * perim), 0.0, 1.0)) if perim > 1e-6 else 0.0

        blob_mask = np.zeros_like(clean_mask)
        cv2.drawContours(blob_mask, [cnt], -1, 255, -1)
        sat_mean = float(hsv[:, :, 1][blob_mask > 0].mean()) / 255.0
        val_mean = float(hsv[:, :, 2][blob_mask > 0].mean()) / 255.0
        color_strength = float(np.clip(0.6 * sat_mean + 0.4 * val_mean, 0.0, 1.0))

        merged_penalty = 0.15 if (circularity < min_circularity or area > 250.0) else 0.0
        conf = float(np.clip(0.6 * circularity + 0.4 * color_strength - merged_penalty, 0.0, 1.0))
        low_conf = circularity < min_circularity

        moments = cv2.moments(cnt)
        if moments["m00"] > 1e-6:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx, cy = bx + bw / 2.0, by + bh / 2.0

        cv2.drawContours(accepted_mask, [cnt], -1, 255, -1)
        raw_candidates.append((cy, cx, area, circularity, conf, low_conf))

    raw_candidates.sort(key=lambda t: (round(t[0], 4), round(t[1], 4), t[2]))

    obs: List[LandmarkObservation] = []
    for idx, (cy, cx, area, circularity, conf, low_conf) in enumerate(raw_candidates):
        det_xy = [round(cx, 3), round(cy, 3)]
        obs.append(
            LandmarkObservation(
                id=f"anon_{idx:02d}",
                x=cx,
                y=cy,
                area=area,
                circularity=round(circularity, 4),
                confidence=round(conf, 4),
                named=False,
                low_confidence=low_conf,
                classification="unassigned_visual_detection",
                manifest_landmark_present=False,
                visual_marker_confirmed=True,
                in_bounds=True,
                manifest_xy=None,
                detected_xy=det_xy,
                aligned_xy=None,
            )
        )

    return accepted_mask, obs


def resolve_image_landmarks(
    bgr: np.ndarray,
    manifest: ManifestParseResult,
    label: str = "image",
    visual_confirm_radius_px: float = 12.0,
) -> Tuple[
    np.ndarray,
    List[LandmarkObservation],
    List[LandmarkObservation],
    List[LandmarkObservation],
    Dict[str, Any],
    List[str],
]:
    """Resolve landmarks using global 1-to-1 assignment between manifest coordinates and green dots."""
    dot_mask, dot_obs = detect_green_dots(bgr)
    warnings: List[str] = list(manifest.warnings)

    if manifest.supplied:
        confirmed: List[LandmarkObservation] = []
        unconfirmed_manifest: List[LandmarkObservation] = list(manifest.out_of_bounds_observations)
        unassigned_visual: List[LandmarkObservation] = []

        if manifest.observations and dot_obs:
            m_pts = np.array([[lm.x, lm.y] for lm in manifest.observations], dtype=np.float64)
            d_pts = np.array([[d.x, d.y] for d in dot_obs], dtype=np.float64)
            assigned_pairs = _max_card_min_dist_assignment(m_pts, d_pts, tolerance_px=visual_confirm_radius_px)
        else:
            assigned_pairs = []

        m_to_d = {mi: di for mi, di, _ in assigned_pairs}
        assigned_d_indices = {di for _, di, _ in assigned_pairs}

        for mi, lm in enumerate(manifest.observations):
            m_xy = lm.manifest_xy if lm.manifest_xy is not None else [round(lm.x, 3), round(lm.y, 3)]
            if mi in m_to_d:
                d_obs = dot_obs[m_to_d[mi]]
                d_xy = [round(d_obs.x, 3), round(d_obs.y, 3)]
                conf = round(float(np.clip(0.5 * lm.confidence + 0.5 * d_obs.confidence, 0.0, 1.0)), 4)
                confirmed.append(
                    LandmarkObservation(
                        id=lm.id,
                        x=d_obs.x,
                        y=d_obs.y,
                        area=d_obs.area,
                        circularity=d_obs.circularity,
                        confidence=conf,
                        named=True,
                        low_confidence=lm.low_confidence or d_obs.low_confidence,
                        classification="named_landmark",
                        manifest_landmark_present=True,
                        visual_marker_confirmed=True,
                        in_bounds=True,
                        manifest_xy=m_xy,
                        detected_xy=d_xy,
                        aligned_xy=None,
                    )
                )
            else:
                warnings.append(
                    f"{label} manifest landmark '{lm.id}' has no visually confirmed green dot within {visual_confirm_radius_px:.1f} px; not counted as visually detected."
                )
                unconfirmed_manifest.append(
                    LandmarkObservation(
                        id=lm.id,
                        x=lm.x,
                        y=lm.y,
                        area=lm.area,
                        circularity=lm.circularity,
                        confidence=round(min(lm.confidence, 0.4), 4),
                        named=True,
                        low_confidence=True,
                        classification="named_landmark",
                        manifest_landmark_present=True,
                        visual_marker_confirmed=False,
                        in_bounds=True,
                        manifest_xy=m_xy,
                        detected_xy=None,
                        aligned_xy=None,
                    )
                )

        for di, d_obs in enumerate(dot_obs):
            if di not in assigned_d_indices:
                unassigned_visual.append(
                    LandmarkObservation(
                        id=f"unassigned_dot_{len(unassigned_visual):02d}",
                        x=d_obs.x,
                        y=d_obs.y,
                        area=d_obs.area,
                        circularity=d_obs.circularity,
                        confidence=d_obs.confidence,
                        named=False,
                        low_confidence=d_obs.low_confidence,
                        classification="unassigned_visual_detection",
                        manifest_landmark_present=False,
                        visual_marker_confirmed=True,
                        in_bounds=True,
                        manifest_xy=None,
                        detected_xy=[round(d_obs.x, 3), round(d_obs.y, 3)],
                        aligned_xy=None,
                    )
                )

        if unassigned_visual:
            warnings.append(
                f"{label} image has {len(unassigned_visual)} unassigned visual green dot(s) not matched to manifest entries."
            )

        excl_mask = dot_mask.copy()
        for lm in manifest.observations:
            if lm.in_bounds:
                cv2.circle(excl_mask, (int(round(lm.x)), int(round(lm.y))), 6, 255, -1)

        counts = {
            "manifest_supplied": True,
            "manifest_empty": manifest.empty,
            "manifest_present_count": len(manifest.observations) + len(manifest.out_of_bounds_observations),
            "in_bounds_manifest_count": len(manifest.observations),
            "out_of_bounds_manifest_count": len(manifest.out_of_bounds_observations),
            "visually_confirmed_count": len(confirmed),
            "unconfirmed_manifest_count": len(unconfirmed_manifest),
            "unassigned_visual_detection_count": len(unassigned_visual),
            "raw_green_dots_detected": len(dot_obs),
        }
        return excl_mask, confirmed, unconfirmed_manifest, unassigned_visual, counts, warnings

    if dot_obs:
        warnings.append(f"{label} has no manifest; using anonymous green-dot detections.")
    counts = {
        "manifest_supplied": False,
        "manifest_empty": False,
        "manifest_present_count": 0,
        "in_bounds_manifest_count": 0,
        "out_of_bounds_manifest_count": 0,
        "visually_confirmed_count": len(dot_obs),
        "unconfirmed_manifest_count": 0,
        "unassigned_visual_detection_count": 0,
        "raw_green_dots_detected": len(dot_obs),
    }
    return dot_mask, dot_obs, [], [], counts, warnings


# ---------------------------------------------------------------------------
# 3. Rat anatomy segmentation & similarity registration (heuristic fallbacks)
# ---------------------------------------------------------------------------

def segment_rat_anatomy(
    bgr: np.ndarray,
    marker_mask: np.ndarray,
    ground_truth_mask: Optional[np.ndarray] = None,
) -> SegmentationResult:
    """Segment rat anatomy using ground-truth mask if supplied, else heuristic fallback."""
    h, w = bgr.shape[:2]
    total_px = float(h * w)
    warnings: List[str] = []

    if ground_truth_mask is not None:
        if not isinstance(ground_truth_mask, np.ndarray) or ground_truth_mask.shape[:2] != (h, w):
            return SegmentationResult(
                reliable=False,
                heuristic_confidence_pct=0.0,
                mask=np.zeros((h, w), dtype=np.uint8),
                bbox_xywh=(0, 0, 0, 0),
                component_count=0,
                diagnostics={
                    "method": "ground_truth_mask",
                    "ground_truth_source": "supplied_mask",
                    "confidence_is_heuristic": False,
                    "reason": "invalid_ground_truth_mask_shape",
                },
                warnings=["Supplied ground-truth mask has invalid shape."],
            )
        gt_bin = (ground_truth_mask > 0).astype(np.uint8) * 255
        if not gt_bin.any():
            return SegmentationResult(
                reliable=False,
                heuristic_confidence_pct=0.0,
                mask=gt_bin,
                bbox_xywh=(0, 0, 0, 0),
                component_count=0,
                diagnostics={
                    "method": "ground_truth_mask",
                    "ground_truth_source": "supplied_mask",
                    "confidence_is_heuristic": False,
                    "reason": "empty_ground_truth_mask",
                },
                warnings=["Supplied ground-truth mask is empty."],
            )
        x, y, bw, bh = cv2.boundingRect(gt_bin)
        n_comp, _, _, _ = cv2.connectedComponentsWithStats(gt_bin)
        return SegmentationResult(
            reliable=True,
            heuristic_confidence_pct=100.0,
            mask=gt_bin,
            bbox_xywh=(int(x), int(y), int(bw), int(bh)),
            component_count=max(0, int(n_comp) - 1),
            diagnostics={
                "method": "ground_truth_mask",
                "ground_truth_source": "supplied_mask",
                "confidence_is_heuristic": False,
            },
            warnings=[],
        )

    if marker_mask.shape[:2] != (h, w):
        return SegmentationResult(
            reliable=False,
            heuristic_confidence_pct=0.0,
            mask=np.zeros((h, w), dtype=np.uint8),
            bbox_xywh=(0, 0, 0, 0),
            component_count=0,
            diagnostics={
                "method": "heuristic_bg_morph_cc",
                "ground_truth_source": "heuristic_fallback",
                "confidence_is_heuristic": True,
                "reason": "marker_mask_shape_mismatch",
            },
            warnings=["Marker mask dimensions do not match image dimensions."],
        )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)

    by = max(2, int(0.03 * h))
    bx = max(2, int(0.03 * w))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:by, :] = True
    border_mask[-by:, :] = True
    border_mask[:, :bx] = True
    border_mask[:, -bx:] = True

    dil_markers = cv2.dilate(marker_mask, np.ones((9, 9), np.uint8)) > 0
    bg_samples = smooth[border_mask & (~dil_markers)]
    bg_median = float(np.median(bg_samples)) if bg_samples.size > 0 else float(np.median(smooth))

    diff_bg = cv2.absdiff(smooth, np.full_like(smooth, int(round(bg_median))))
    _, fg_raw = cv2.threshold(diff_bg, 22, 255, cv2.THRESH_BINARY)
    fg_raw[border_mask] = 0

    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg_clean = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, open_k)
    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, close_k)

    fg_clean[dil_markers] = 0
    fg_clean[border_mask] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_clean)
    if num_labels <= 1:
        warnings.append("No foreground anatomical components detected.")
        return SegmentationResult(
            reliable=False,
            heuristic_confidence_pct=0.0,
            mask=np.zeros((h, w), dtype=np.uint8),
            bbox_xywh=(0, 0, 0, 0),
            component_count=0,
            diagnostics={
                "method": "heuristic_bg_morph_cc",
                "ground_truth_source": "heuristic_fallback",
                "confidence_is_heuristic": True,
                "reason": "no_foreground_components",
            },
            warnings=warnings,
        )

    candidates: List[Tuple[int, float, Tuple[float, float], Tuple[int, int, int, int]]] = []
    for i in range(1, num_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        left = int(stats[i, cv2.CC_STAT_LEFT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        cw_b = int(stats[i, cv2.CC_STAT_WIDTH])
        ch_b = int(stats[i, cv2.CC_STAT_HEIGHT])
        touches_border = (left <= bx) or (top <= by) or ((left + cw_b) >= (w - bx)) or ((top + ch_b) >= (h - by))

        if area > 0.70 * total_px:
            continue
        if touches_border and area > 0.25 * total_px:
            continue
        if area >= max(16.0, 0.0005 * total_px):
            candidates.append((i, area, (float(centroids[i][0]), float(centroids[i][1])), (left, top, cw_b, ch_b)))

    if not candidates:
        warnings.append("No plausible foreground anatomy components remained after border/size filtering.")
        return SegmentationResult(
            reliable=False,
            heuristic_confidence_pct=5.0,
            mask=np.zeros((h, w), dtype=np.uint8),
            bbox_xywh=(0, 0, 0, 0),
            component_count=0,
            diagnostics={
                "method": "heuristic_bg_morph_cc",
                "ground_truth_source": "heuristic_fallback",
                "confidence_is_heuristic": True,
                "reason": "no_plausible_anatomy_candidate",
            },
            warnings=warnings,
        )

    primary_idx, primary_area, primary_center, _ = max(candidates, key=lambda item: item[1])
    max_appendage_dist = 0.45 * math.hypot(float(w), float(h))

    kept_mask = np.zeros((h, w), dtype=np.uint8)
    kept_ids: List[int] = []
    for idx, area, (cx_i, cy_i), _ in candidates:
        dist = math.hypot(cx_i - primary_center[0], cy_i - primary_center[1])
        if idx == primary_idx or (dist <= max_appendage_dist and area >= 0.015 * primary_area):
            kept_mask[labels == idx] = 255
            kept_ids.append(idx)

    flood = kept_mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    holes[border_mask] = 0
    final_mask = cv2.bitwise_or(kept_mask, holes)
    final_mask[dil_markers] = 0

    anat_px = float((final_mask > 0).sum())
    area_frac = anat_px / max(total_px, 1.0)
    x, y, bw, bh = cv2.boundingRect(final_mask)
    bbox_area = max(float(bw * bh), 1.0)
    bbox_fill = anat_px / bbox_area
    aspect_ratio = float(bw) / max(float(bh), 1.0)

    kept_centroids = [np.array(centroids[kid], dtype=np.float64) for kid in kept_ids]
    if len(kept_centroids) > 1:
        dists_to_primary = [float(np.linalg.norm(c - np.array(primary_center))) for c in kept_centroids]
        max_comp_gap_norm = max(dists_to_primary) / max(math.hypot(float(w), float(h)), 1.0)
    else:
        max_comp_gap_norm = 0.0

    touches_excluded_border = bool(
        (x <= bx and (final_mask[:, :bx] > 0).any())
        or ((x + bw) >= (w - bx) and (final_mask[:, -bx:] > 0).any())
        or (y <= by and (final_mask[:by, :] > 0).any())
        or ((y + bh) >= (h - by) and (final_mask[-by:, :] > 0).any())
    )

    checks = {
        "area_in_plausible_range": bool(0.015 <= area_frac <= 0.70),
        "not_over_segmented": bool(area_frac <= 0.70),
        "bbox_plausible": bool(bw >= 20 and bh >= 20 and 0.15 <= bbox_fill <= 0.98),
        "shape_aspect_plausible": bool(0.25 <= aspect_ratio <= 4.0),
        "component_continuity_plausible": bool(max_comp_gap_norm <= 0.45),
        "avoids_excluded_border": bool(not touches_excluded_border),
        "reasonable_component_count": bool(1 <= len(kept_ids) <= 12),
    }

    for k, passed in checks.items():
        if not passed:
            warnings.append(f"Heuristic segmentation check failed: {k}.")

    reliable = all(checks.values())
    if reliable:
        area_term = 1.0 - min(abs(area_frac - 0.25) / 0.25, 1.0)
        fill_term = 1.0 - min(abs(bbox_fill - 0.55) / 0.45, 1.0)
        cont_term = 1.0 - min(max_comp_gap_norm / 0.45, 1.0)
        heur_conf = round(float(np.clip((0.40 * area_term + 0.30 * fill_term + 0.30 * cont_term) * 100.0, 0.0, 100.0)), 2)
    else:
        heur_conf = 10.0

    return SegmentationResult(
        reliable=reliable,
        heuristic_confidence_pct=heur_conf,
        mask=final_mask,
        bbox_xywh=(int(x), int(y), int(bw), int(bh)),
        component_count=len(kept_ids),
        diagnostics={
            "method": "heuristic_bg_morph_cc",
            "ground_truth_source": "heuristic_fallback",
            "confidence_is_heuristic": True,
            "anatomy_area_fraction": round(area_frac, 4),
            "bbox_fill_ratio": round(bbox_fill, 4),
            "bbox_aspect_ratio": round(aspect_ratio, 3),
            "max_component_gap_norm": round(max_comp_gap_norm, 4),
            "kept_components": len(kept_ids),
            "total_fg_components": max(0, num_labels - 1),
            "checks": checks,
        },
        warnings=warnings,
    )


def _validate_similarity_matrix(
    M: Optional[np.ndarray],
    min_scale: float,
    max_scale: float,
    max_angle_deg: float,
) -> Tuple[bool, Optional[float], Optional[float], Optional[List[float]], List[str]]:
    """Explicitly verify M is a finite, non-degenerate similarity matrix."""
    reasons: List[str] = []
    if M is None or not isinstance(M, np.ndarray) or M.shape != (2, 3):
        return False, None, None, None, ["Affine matrix is missing or not 2x3."]
    if not np.isfinite(M).all():
        return False, None, None, None, ["Affine matrix contains NaN or infinite values."]

    a, b, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    c, d, ty = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])

    sx = math.hypot(a, c)
    sy = math.hypot(b, d)
    if not (math.isfinite(sx) and math.isfinite(sy)) or sx <= 1e-6 or sy <= 1e-6:
        reasons.append("Matrix has zero or non-finite axis norm.")
        return False, None, None, None, reasons

    scale_anisotropy = abs(sx - sy) / max(sx, sy, 1e-6)
    dot_orth = abs(a * b + c * d) / max(sx * sy, 1e-6)
    if scale_anisotropy > 0.08 or dot_orth > 0.08:
        reasons.append(
            f"Matrix deviates from valid similarity transform (anisotropy={scale_anisotropy:.3f}, orthogonality={dot_orth:.3f})."
        )

    det = a * d - b * c
    if not math.isfinite(det) or det <= 1e-6:
        reasons.append(f"Matrix determinant ({det:.4f}) is non-positive or degenerate.")
        return False, None, None, None, reasons

    scale = 0.5 * (sx + sy)
    angle_deg = math.degrees(math.atan2(c, a))
    if not (math.isfinite(scale) and scale > 0.0 and math.isfinite(angle_deg) and math.isfinite(tx) and math.isfinite(ty)):
        reasons.append("Decomposed similarity parameters are invalid or non-finite.")
        return False, None, None, None, reasons

    if not (min_scale <= scale <= max_scale):
        reasons.append(f"Estimated scale {scale:.4f} outside bounds [{min_scale}, {max_scale}].")
    if abs(angle_deg) > max_angle_deg:
        reasons.append(f"Estimated rotation {angle_deg:.2f} deg exceeds +/-{max_angle_deg} deg.")

    return len(reasons) == 0, round(scale, 4), round(angle_deg, 2), [round(tx, 2), round(ty, 2)], reasons


def _spatial_spread(pts: np.ndarray, shape_hw: Tuple[int, int]) -> float:
    """Normalized 2D bounding spread of points in [0, 1]."""
    if pts.size == 0 or len(pts) < 4:
        return 0.0
    h, w = shape_hw
    x_span = float(pts[:, 0].max() - pts[:, 0].min()) / max(float(w), 1.0)
    y_span = float(pts[:, 1].max() - pts[:, 1].min()) / max(float(h), 1.0)
    return float(np.clip(math.sqrt(max(0.0, x_span * y_span)) * 2.0, 0.0, 1.0))


def register_similarity(
    ref_bgr: np.ndarray,
    comp_bgr: np.ndarray,
    ref_marker_mask: np.ndarray,
    comp_marker_mask: np.ndarray,
    ref_seg: SegmentationResult,
    comp_seg: SegmentationResult,
    min_scale: float = 0.4,
    max_scale: float = 2.5,
    max_angle_deg: float = 45.0,
    max_reproj_err_px: float = 4.5,
) -> RegistrationResult:
    """Register comparison onto reference using similarity transform only (heuristic fallback)."""
    rh, rw = ref_bgr.shape[:2]
    ch, cw = comp_bgr.shape[:2]
    warnings: List[str] = []

    base_diag: Dict[str, Any] = {
        "method": "orb_ransac_similarity",
        "ground_truth_source": "heuristic_fallback",
        "confidence_is_heuristic": True,
        "orb_keypoints_ref": 0,
        "orb_keypoints_comp": 0,
        "accepted_matches": 0,
        "ransac_inliers": 0,
        "inlier_ratio": 0.0,
        "src_spread": 0.0,
        "dst_spread": 0.0,
        "anatomy_iou": 0.0,
        "reprojection_error_px": None,
    }

    if not ref_seg.reliable or not comp_seg.reliable:
        warnings.append("Registration rejected: rat anatomy segmentation is not reliable in one or both images.")
        return RegistrationResult(
            reliable=False,
            heuristic_confidence_pct=0.0,
            method="orb_ransac_similarity",
            scale=None,
            rotation_deg=None,
            translation_px=None,
            matrix_2x3=None,
            diagnostics=base_diag,
            warnings=warnings,
        )

    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    comp_gray = cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2GRAY)

    ref_feat_mask = ((ref_seg.mask > 0) & (cv2.dilate(ref_marker_mask, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8) * 255
    comp_feat_mask = ((comp_seg.mask > 0) & (cv2.dilate(comp_marker_mask, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8) * 255

    orb = cv2.ORB_create(nfeatures=5000, fastThreshold=8)
    kp_r, desc_r = orb.detectAndCompute(ref_gray, ref_feat_mask)
    kp_c, desc_c = orb.detectAndCompute(comp_gray, comp_feat_mask)

    n_kp_r = 0 if kp_r is None else len(kp_r)
    n_kp_c = 0 if kp_c is None else len(kp_c)
    base_diag["orb_keypoints_ref"] = n_kp_r
    base_diag["orb_keypoints_comp"] = n_kp_c

    if desc_r is None or desc_c is None or n_kp_r < 8 or n_kp_c < 8:
        warnings.append(f"Insufficient anatomical ORB keypoints (ref={n_kp_r}, comp={n_kp_c}).")
        return RegistrationResult(
            reliable=False,
            heuristic_confidence_pct=0.0,
            method="orb_ransac_similarity",
            scale=None,
            rotation_deg=None,
            translation_px=None,
            matrix_2x3=None,
            diagnostics=base_diag,
            warnings=warnings,
        )

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = matcher.knnMatch(desc_c, desc_r, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    base_diag["accepted_matches"] = len(good)

    if len(good) < 8:
        warnings.append(f"Insufficient accepted feature matches ({len(good)} < 8).")
        return RegistrationResult(
            reliable=False,
            heuristic_confidence_pct=0.0,
            method="orb_ransac_similarity",
            scale=None,
            rotation_deg=None,
            translation_px=None,
            matrix_2x3=None,
            diagnostics=base_diag,
            warnings=warnings,
        )

    src_pts = np.float32([kp_c[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    M, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.5,
        maxIters=2500,
        confidence=0.995,
    )

    if M is None or inlier_mask is None:
        warnings.append("RANSAC failed to estimate a similarity transform.")
        return RegistrationResult(
            reliable=False,
            heuristic_confidence_pct=0.0,
            method="orb_ransac_similarity",
            scale=None,
            rotation_deg=None,
            translation_px=None,
            matrix_2x3=None,
            diagnostics=base_diag,
            warnings=warnings,
        )

    inl_bool = inlier_mask.ravel().astype(bool)
    inliers = int(inl_bool.sum())
    inlier_ratio = float(inliers / max(len(good), 1))

    inl_src = src_pts.reshape(-1, 2)[inl_bool]
    inl_dst = dst_pts.reshape(-1, 2)[inl_bool]
    src_spread = _spatial_spread(inl_src, (ch, cw))
    dst_spread = _spatial_spread(inl_dst, (rh, rw))

    reproj_err: Optional[float] = None
    if inliers > 0:
        proj_dst = cv2.transform(src_pts[inl_bool], M).reshape(-1, 2)
        reproj_err = float(np.linalg.norm(proj_dst - inl_dst, axis=1).mean())

    mat_ok, scale, angle_deg, trans_px, mat_reasons = _validate_similarity_matrix(
        M, min_scale=min_scale, max_scale=max_scale, max_angle_deg=max_angle_deg
    )
    if not mat_ok:
        warnings.extend(mat_reasons)

    if inliers < 8:
        warnings.append(f"Insufficient RANSAC inliers ({inliers} < 8).")
    if inlier_ratio < 0.35:
        warnings.append(f"Low RANSAC inlier ratio ({inlier_ratio:.2f} < 0.35).")
    if src_spread < 0.15 or dst_spread < 0.15:
        warnings.append(
            f"Inliers too clustered in source ({src_spread:.2f}) or destination ({dst_spread:.2f}) image (< 0.15)."
        )
    if reproj_err is None or not math.isfinite(reproj_err) or reproj_err > max_reproj_err_px:
        warnings.append(
            f"Mean reprojection error ({reproj_err if reproj_err is not None else 'N/A'}) exceeds {max_reproj_err_px} px."
        )

    anat_iou = 0.0
    if mat_ok and M is not None:
        warped_rat = cv2.warpAffine(comp_seg.mask, M, (rw, rh), flags=cv2.INTER_NEAREST) > 0
        ref_rat_bool = ref_seg.mask > 0
        union = float(np.logical_or(warped_rat, ref_rat_bool).sum())
        anat_iou = float(np.logical_and(warped_rat, ref_rat_bool).sum() / union) if union > 0 else 0.0
        if anat_iou < 0.45:
            warnings.append(f"Aligned rat anatomy IoU ({anat_iou:.2f}) below 0.45.")

    reliable = len(warnings) == 0
    err_score = 1.0 - min((reproj_err or max_reproj_err_px) / max_reproj_err_px, 1.0)
    min_spread = min(src_spread, dst_spread)
    heur_conf = round(
        float(
            np.clip(
                100.0 * (0.35 * anat_iou + 0.25 * min(inlier_ratio, 1.0) + 0.20 * min_spread + 0.20 * err_score),
                0.0,
                100.0,
            )
        ),
        2,
    )
    if not reliable:
        heur_conf = min(heur_conf, 30.0)

    diag = {
        "method": "orb_ransac_similarity",
        "ground_truth_source": "heuristic_fallback",
        "confidence_is_heuristic": True,
        "orb_keypoints_ref": n_kp_r,
        "orb_keypoints_comp": n_kp_c,
        "accepted_matches": len(good),
        "ransac_inliers": inliers,
        "inlier_ratio": round(inlier_ratio, 4),
        "src_spread": round(src_spread, 4),
        "dst_spread": round(dst_spread, 4),
        "anatomy_iou": round(anat_iou, 4),
        "reprojection_error_px": round(reproj_err, 3) if (reproj_err is not None and math.isfinite(reproj_err)) else None,
    }

    return RegistrationResult(
        reliable=reliable,
        heuristic_confidence_pct=heur_conf,
        method="orb_ransac_similarity",
        scale=scale,
        rotation_deg=angle_deg,
        translation_px=trans_px,
        matrix_2x3=M.astype(np.float64) if (reliable and M is not None) else None,
        diagnostics=diag,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 4. Named identity matching, completeness, and positional accuracy
# ---------------------------------------------------------------------------

def determine_evaluation_mode(
    ref_manifest: ManifestParseResult,
    comp_manifest: ManifestParseResult,
) -> Tuple[Optional[str], List[str]]:
    """Determine mode ('named_calibration' or 'anonymous_visual') or detect identity_mode_mismatch."""
    if ref_manifest.supplied and comp_manifest.supplied:
        return "named_calibration", []
    if (not ref_manifest.supplied) and (not comp_manifest.supplied):
        return "anonymous_visual", []
    return None, [
        "identity_mode_mismatch: one image supplied a named landmark manifest while the other did not."
    ]


def compute_position_accuracy_pct(mean_err_px: Optional[float], tolerance_px: float) -> Optional[float]:
    """Compute continuous position accuracy (0-100%) from mean positional error and tolerance."""
    if mean_err_px is None or not math.isfinite(mean_err_px) or tolerance_px <= 0.0:
        return None
    acc = 100.0 * max(0.0, 1.0 - (mean_err_px / tolerance_px))
    return round(float(np.clip(acc, 0.0, 100.0)), 2)


def match_landmarks(
    ref_confirmed: Sequence[LandmarkObservation],
    comp_confirmed_aligned: Sequence[LandmarkObservation],
    ref_unassigned_visual: Sequence[LandmarkObservation],
    comp_unassigned_visual: Sequence[LandmarkObservation],
    ref_manifest_counts: Dict[str, Any],
    comp_manifest_counts: Dict[str, Any],
    expected_ids: Sequence[str],
    rat_bbox_xywh: Tuple[int, int, int, int],
    tolerance_px: float = 12.0,
    mode: Optional[str] = "named_calibration",
    total_comp_unassigned_count: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Match named landmarks by ID across all common IDs regardless of positional error.

    Separates:
    - `detected_count` / `reference_detected` / `comparison_detected`: visually confirmed markers
    - `identity_matched_count`: common IDs present in both images (regardless of tolerance)
    - `within_tolerance_count`: common IDs with positional error <= tolerance_px
    - `missing_ids`: approved IDs not visually detected in comparison
    - `additional_detection_count`: all unassigned visual detections in comparison (including out-of-frame)
    - `marker_detection_completeness_pct`: comparison detected approved IDs / expected_count
    - `marker_position_accuracy_pct` & `mean_error_px`: calculated across ALL common IDs
    """
    warnings: List[str] = []
    if isinstance(tolerance_px, bool) or not math.isfinite(float(tolerance_px)) or float(tolerance_px) <= 0.0:
        raise ValueError(f"Tolerance must be a positive finite number, got {tolerance_px}.")
    tol = float(tolerance_px)

    _, _, bw, bh = rat_bbox_xywh
    anat_diag = max(math.hypot(float(bw), float(bh)), 1.0)
    expected_list = list(expected_ids)
    expected_set = set(expected_list)
    expected_count = len(expected_list)

    ref_valid = [lm for lm in ref_confirmed if lm.in_bounds and lm.visual_marker_confirmed]
    comp_valid = [lm for lm in comp_confirmed_aligned if lm.in_bounds and lm.visual_marker_confirmed]

    all_confirmed = ref_valid + comp_valid
    if all_confirmed:
        det_conf_pct: Optional[float] = round(float(np.mean([o.confidence for o in all_confirmed]) * 100.0), 2)
    else:
        det_conf_pct = None
        warnings.append("Zero visually confirmed landmarks detected; detection_confidence_pct is null.")

    low_conf_ids = sorted({o.id for o in all_confirmed if o.low_confidence})

    cmp_unassigned_total = (
        int(total_comp_unassigned_count)
        if total_comp_unassigned_count is not None
        else len(comp_unassigned_visual)
    )

    if mode is None:
        return {
            "mode": "identity_mode_mismatch",
            "expected_count": expected_count,
            "detected_count": len(comp_valid),
            "reference_detected": len(ref_valid),
            "comparison_detected": len(comp_valid),
            "manifest_coverage_pct": {
                "reference": round((min(int(ref_manifest_counts.get("in_bounds_manifest_count", 0)), expected_count) / max(expected_count, 1)) * 100.0, 2),
                "comparison": round((min(int(comp_manifest_counts.get("in_bounds_manifest_count", 0)), expected_count) / max(expected_count, 1)) * 100.0, 2),
            },
            "visual_detection_pct": {
                "reference": round((min(len(ref_valid), expected_count) / max(expected_count, 1)) * 100.0, 2),
                "comparison": round((min(len(comp_valid), expected_count) / max(expected_count, 1)) * 100.0, 2),
            },
            "marker_detection_completeness_pct": None,
            "marker_position_accuracy_pct": None,
            "position_agreement_pct": None,
            "identity_matched_count": None,
            "within_tolerance_count": None,
            "matched_count": None,
            "missing_count": None,
            "additional_count": None,
            "additional_detection_count": cmp_unassigned_total,
            "detection_confidence_pct": det_conf_pct,
            "mean_error_px": None,
            "mean_error_normalized": None,
            "missing_ids": [],
            "additional_ids": [],
            "low_confidence_ids": low_conf_ids,
            "matched_obs_pairs": [],
            "unassigned_visual_detections": {
                "reference": [u.__dict__ for u in ref_unassigned_visual],
                "comparison": [u.__dict__ for u in comp_unassigned_visual],
            },
            "matches": [],
        }, warnings

    matches: List[Dict[str, Any]] = []
    matched_ref_ids = set()
    matched_cmp_ids = set()
    matched_obs_pairs: List[Tuple[int, int]] = []
    within_tol_count = 0

    if mode == "named_calibration":
        ref_by_id = {lm.id: lm for lm in ref_valid}
        comp_by_id = {lm.id: lm for lm in comp_valid}

        # Match by ID across ALL common IDs regardless of positional error
        common_ids = sorted(set(ref_by_id.keys()) & set(comp_by_id.keys()))
        for mid in common_ids:
            r_lm = ref_by_id[mid]
            c_lm = comp_by_id[mid]
            err_px = float(math.hypot(r_lm.x - c_lm.x, r_lm.y - c_lm.y))
            within_tol = bool(err_px <= tol)
            if within_tol:
                within_tol_count += 1
            else:
                warnings.append(
                    f"Landmark '{mid}' matched by ID with positional error {err_px:.2f} px exceeding tolerance ({tol:.2f} px)."
                )

            matches.append(
                {
                    "reference_id": r_lm.id,
                    "comparison_id": c_lm.id,
                    "error_px": round(err_px, 3),
                    "error_normalized": round(err_px / anat_diag, 5),
                    "within_tolerance": within_tol,
                    "ref_manifest_xy": r_lm.manifest_xy,
                    "ref_detected_xy": r_lm.detected_xy if r_lm.detected_xy is not None else [round(r_lm.x, 3), round(r_lm.y, 3)],
                    "comp_manifest_xy": c_lm.manifest_xy,
                    "comp_detected_xy": c_lm.detected_xy,
                    "comp_aligned_xy": c_lm.aligned_xy if c_lm.aligned_xy is not None else [round(c_lm.x, 3), round(c_lm.y, 3)],
                }
            )
            matched_ref_ids.add(r_lm.id)
            matched_cmp_ids.add(c_lm.id)

        ref_manifest_cnt = int(ref_manifest_counts.get("in_bounds_manifest_count", 0))
        comp_manifest_cnt = int(comp_manifest_counts.get("in_bounds_manifest_count", 0))

        # Approved IDs visually detected in comparison (independent of positional error)
        comp_approved_detected_ids = {lm.id for lm in comp_valid if lm.id in expected_set}
        ref_approved_detected_ids = {lm.id for lm in ref_valid if lm.id in expected_set}

        # Missing: approved IDs not visually detected in comparison
        missing_ids = [eid for eid in expected_list if eid not in comp_approved_detected_ids]

        extra_named_ids = [
            lm.id
            for lm in comp_valid
            if (lm.id not in matched_cmp_ids) and (lm.id not in expected_set)
        ]
        additional_ids = extra_named_ids + [u.id for u in comp_unassigned_visual]

        ref_manifest_cov_pct = round((min(ref_manifest_cnt, expected_count) / max(expected_count, 1)) * 100.0, 2)
        comp_manifest_cov_pct = round((min(comp_manifest_cnt, expected_count) / max(expected_count, 1)) * 100.0, 2)
        ref_visual_cov_pct = round((len(ref_approved_detected_ids) / max(expected_count, 1)) * 100.0, 2)
        comp_visual_cov_pct = round((len(comp_approved_detected_ids) / max(expected_count, 1)) * 100.0, 2)

        # Detection completeness = comparison detected approved IDs / expected IDs
        detection_completeness_pct = round((len(comp_approved_detected_ids) / max(expected_count, 1)) * 100.0, 2)
        detected_count = len(comp_approved_detected_ids)

    elif mode == "anonymous_visual":
        if ref_valid and comp_valid:
            r_pts = np.array([[lm.x, lm.y] for lm in ref_valid], dtype=np.float64)
            c_pts = np.array([[lm.x, lm.y] for lm in comp_valid], dtype=np.float64)
            raw_pairs = _max_card_min_dist_assignment(r_pts, c_pts, tolerance_px=tol)
            for ri, ci, d in raw_pairs:
                r_lm = ref_valid[ri]
                c_lm = comp_valid[ci]
                within_tol = bool(d <= tol)
                if within_tol:
                    within_tol_count += 1
                matches.append(
                    {
                        "reference_id": r_lm.id,
                        "comparison_id": c_lm.id,
                        "ref_index": ri,
                        "comp_index": ci,
                        "error_px": round(d, 3),
                        "error_normalized": round(d / anat_diag, 5),
                        "within_tolerance": within_tol,
                        "ref_manifest_xy": None,
                        "ref_detected_xy": r_lm.detected_xy if r_lm.detected_xy is not None else [round(r_lm.x, 3), round(r_lm.y, 3)],
                        "comp_manifest_xy": None,
                        "comp_detected_xy": c_lm.detected_xy,
                        "comp_aligned_xy": c_lm.aligned_xy if c_lm.aligned_xy is not None else [round(c_lm.x, 3), round(c_lm.y, 3)],
                    }
                )
                matched_ref_ids.add(r_lm.id)
                matched_cmp_ids.add(c_lm.id)
                matched_obs_pairs.append((ri, ci))

        missing_ids = [lm.id for lm in ref_valid if lm.id not in matched_ref_ids]
        additional_ids = [lm.id for lm in comp_valid if lm.id not in matched_cmp_ids]
        cmp_unassigned_total = len(additional_ids)

        ref_manifest_cov_pct = 0.0
        comp_manifest_cov_pct = 0.0
        denom_exp = max(expected_count, len(ref_valid), len(comp_valid), 1)
        ref_visual_cov_pct = round(min(len(ref_valid) / denom_exp, 1.0) * 100.0, 2)
        comp_visual_cov_pct = round(min(len(comp_valid) / denom_exp, 1.0) * 100.0, 2)

        denom = len(ref_valid) + len(comp_valid)
        detection_completeness_pct = 100.0 if denom == 0 else round((2.0 * len(matches) / denom) * 100.0, 2)
        detected_count = len(comp_valid)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    identity_matched_count = len(matches)
    missing_count = len(missing_ids)
    additional_count = max(len(additional_ids), cmp_unassigned_total)

    if identity_matched_count > 0:
        mean_err_px: Optional[float] = round(float(np.mean([m["error_px"] for m in matches])), 3)
        mean_err_norm: Optional[float] = round(float(np.mean([m["error_normalized"] for m in matches])), 5)
        pos_accuracy_pct: Optional[float] = compute_position_accuracy_pct(mean_err_px, tol)
    else:
        mean_err_px = None
        mean_err_norm = None
        pos_accuracy_pct = None

    return {
        "mode": mode,
        "expected_count": expected_count,
        "detected_count": detected_count,
        "reference_detected": len(ref_valid),
        "comparison_detected": len(comp_valid),
        "manifest_coverage_pct": {
            "reference": ref_manifest_cov_pct,
            "comparison": comp_manifest_cov_pct,
        },
        "visual_detection_pct": {
            "reference": ref_visual_cov_pct,
            "comparison": comp_visual_cov_pct,
        },
        "marker_detection_completeness_pct": detection_completeness_pct,
        "marker_position_accuracy_pct": pos_accuracy_pct,
        "position_agreement_pct": pos_accuracy_pct,
        "identity_matched_count": identity_matched_count,
        "within_tolerance_count": within_tol_count,
        "matched_count": identity_matched_count,
        "missing_count": missing_count,
        "additional_count": additional_count,
        "additional_detection_count": cmp_unassigned_total,
        "detection_confidence_pct": det_conf_pct,
        "mean_error_px": mean_err_px,
        "mean_error_normalized": mean_err_norm,
        "missing_ids": missing_ids,
        "additional_ids": additional_ids,
        "low_confidence_ids": low_conf_ids,
        "matched_obs_pairs": matched_obs_pairs,
        "unassigned_visual_detections": {
            "reference": [u.__dict__ for u in ref_unassigned_visual],
            "comparison": [u.__dict__ for u in comp_unassigned_visual],
        },
        "matches": matches,
    }, warnings


# ---------------------------------------------------------------------------
# 5. Coverage, anatomical overlap & boundary-eroded anatomy-only SSIM
# ---------------------------------------------------------------------------

def compute_coverage_and_anatomy_overlap(
    comp_shape_hw: Tuple[int, int],
    ref_seg: SegmentationResult,
    comp_aligned_mask: np.ndarray,
    M: np.ndarray,
    erode_frac: float = 0.005,
    min_erode_px: int = 2,
) -> Tuple[np.ndarray, float, float]:
    """Compute valid image coverage mask, image_coverage_pct, and anatomy_iou_pct."""
    rh, rw = ref_seg.mask.shape[:2]
    ch, cw = comp_shape_hw

    ones_comp = np.full((ch, cw), 255, dtype=np.uint8)
    coverage = cv2.warpAffine(ones_comp, M, (rw, rh), flags=cv2.INTER_NEAREST) > 0

    erode_k = max(min_erode_px, int(round(min(rh, rw) * erode_frac)))
    if erode_k % 2 == 0:
        erode_k += 1
    coverage_valid = cv2.erode(coverage.astype(np.uint8), np.ones((erode_k, erode_k), np.uint8)) > 0

    image_coverage_pct = round(float(coverage_valid.mean() * 100.0), 2)

    ref_anat = (ref_seg.mask > 0) & coverage_valid
    cmp_anat = (comp_aligned_mask > 0) & coverage_valid
    union = float(np.logical_or(ref_anat, cmp_anat).sum())
    anatomy_iou_pct = round(float(np.logical_and(ref_anat, cmp_anat).sum() / union * 100.0), 2) if union > 0 else 0.0

    return coverage_valid, image_coverage_pct, anatomy_iou_pct


def compute_structural_similarity(
    ref_bgr: np.ndarray,
    comp_aligned_bgr: np.ndarray,
    ref_seg: SegmentationResult,
    comp_aligned_mask: np.ndarray,
    ref_marker_mask: np.ndarray,
    comp_aligned_marker_mask: np.ndarray,
    coverage_valid: np.ndarray,
    min_valid_anatomy_pct: float = 25.0,
) -> Tuple[Optional[float], float, List[str]]:
    """Compute anatomy-only SSIM (0-100%) accounting for Gaussian blur & SSIM window boundaries."""
    warnings: List[str] = []
    if not ref_seg.reliable or (ref_seg.mask == 0).all():
        warnings.append("Structural similarity omitted: reference anatomy segmentation unreliable or empty.")
        return None, 0.0, warnings
    if comp_aligned_mask is None or comp_aligned_mask.shape != ref_seg.mask.shape or (comp_aligned_mask == 0).all():
        warnings.append("Structural similarity omitted: aligned comparison anatomy mask missing or empty.")
        return None, 0.0, warnings
    if ref_bgr.shape != comp_aligned_bgr.shape:
        warnings.append("Structural similarity omitted: aligned image shapes do not match.")
        return None, 0.0, warnings

    target_hw = ref_bgr.shape[:2]
    for name, arr in (
        ("coverage_valid", coverage_valid),
        ("ref_marker_mask", ref_marker_mask),
        ("comp_aligned_marker_mask", comp_aligned_marker_mask),
    ):
        if not isinstance(arr, np.ndarray) or arr.shape[:2] != target_hw:
            warnings.append(f"Structural similarity omitted: '{name}' dimensions do not match {target_hw}.")
            return None, 0.0, warnings

    # GaussianBlur with (5, 5) kernel has half-width 2 px
    blur_ksize = 5
    blur_half = blur_ksize // 2
    g_ref = cv2.GaussianBlur(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), (blur_ksize, blur_ksize), 0.8)
    g_cmp = cv2.GaussianBlur(cv2.cvtColor(comp_aligned_bgr, cv2.COLOR_BGR2GRAY), (blur_ksize, blur_ksize), 0.8)

    min_side = min(g_ref.shape[0], g_ref.shape[1])
    win_size = 7 if min_side >= 7 else (min_side if min_side % 2 == 1 else max(3, min_side - 1))
    if win_size < 3:
        warnings.append("Image too small for valid SSIM window; structural similarity set to null.")
        return None, 0.0, warnings

    ref_anat = ref_seg.mask > 0
    cmp_anat = comp_aligned_mask > 0
    valid_anat_overlap = (coverage_valid > 0) & ref_anat & cmp_anat

    # Account for both Gaussian blur neighborhood and half SSIM window size
    total_boundary_half = blur_half + max(1, win_size // 2)
    erode_kernel = np.ones((2 * total_boundary_half + 1, 2 * total_boundary_half + 1), np.uint8)
    interior_anat = cv2.erode(valid_anat_overlap.astype(np.uint8), erode_kernel) > 0

    marker_excl = cv2.dilate(
        cv2.bitwise_or((ref_marker_mask > 0).astype(np.uint8) * 255, (comp_aligned_marker_mask > 0).astype(np.uint8) * 255),
        np.ones((11, 11), np.uint8),
    ) > 0
    eval_mask = interior_anat & (~marker_excl)

    ref_anat_px = float(ref_anat.sum())
    valid_anat_pct = round(float((eval_mask.sum() / max(ref_anat_px, 1.0)) * 100.0), 2)

    if valid_anat_pct < min_valid_anatomy_pct or int(eval_mask.sum()) < 32:
        warnings.append(
            f"Valid interior overlapping rat anatomy ({valid_anat_pct:.1f}%) below {min_valid_anatomy_pct}%; structural similarity set to null."
        )
        return None, valid_anat_pct, warnings

    try:
        _, smap = ssim(g_ref, g_cmp, win_size=win_size, full=True, data_range=255)
    except Exception as exc:
        warnings.append(f"SSIM computation failed ({exc}); structural similarity set to null.")
        return None, valid_anat_pct, warnings

    if not isinstance(smap, np.ndarray) or smap.shape != eval_mask.shape:
        warnings.append("SSIM output shape mismatch; structural similarity set to null.")
        return None, valid_anat_pct, warnings

    masked_vals = smap[eval_mask]
    finite_vals = masked_vals[np.isfinite(masked_vals)]
    if finite_vals.size == 0:
        warnings.append("SSIM produced no finite values in valid anatomy region; structural similarity set to null.")
        return None, valid_anat_pct, warnings

    ssim_val = float(np.clip(finite_vals.mean(), 0.0, 1.0))
    return round(ssim_val * 100.0, 2), valid_anat_pct, warnings


# ---------------------------------------------------------------------------
# 6. Gated overall resemblance score
# ---------------------------------------------------------------------------

def compute_overall_resemblance(
    reg: RegistrationResult,
    seg_both_reliable: bool,
    structural_pct: Optional[float],
    valid_anat_pct: float,
    landmark_summary: Dict[str, Any],
    mode_valid: bool,
    manifest_empty: bool,
    require_named_ids: bool = True,
    min_comparison_completeness_pct: float = 50.0,
) -> Tuple[Optional[float], List[str]]:
    """Compute gated overall resemblance score (0-100%) only when all gates pass."""
    gates_failed: List[str] = []

    if not mode_valid:
        gates_failed.append("landmark_identity_mode_mismatch")
    if manifest_empty:
        gates_failed.append("empty_landmark_manifest")
    if not reg.reliable:
        gates_failed.append("registration_unreliable")
    if not seg_both_reliable:
        gates_failed.append("segmentation_unreliable")
    if structural_pct is None or valid_anat_pct < 25.0:
        gates_failed.append("invalid_or_insufficient_structural_similarity")
    if require_named_ids and landmark_summary.get("mode") != "named_calibration":
        gates_failed.append("named_calibration_required")

    matched_cnt = landmark_summary.get("identity_matched_count")
    if matched_cnt is None or int(matched_cnt) < 1:
        gates_failed.append("no_valid_landmark_matches")

    pos_acc = landmark_summary.get("marker_position_accuracy_pct")
    if pos_acc is None:
        gates_failed.append("missing_marker_position_accuracy")

    comp_vis_det_pct = float((landmark_summary.get("visual_detection_pct") or {}).get("comparison", 0.0))
    if comp_vis_det_pct < min_comparison_completeness_pct:
        gates_failed.append(
            f"insufficient_comparison_visual_detection ({comp_vis_det_pct:.1f}% < {min_comparison_completeness_pct:.1f}%)"
        )

    det_conf = landmark_summary.get("detection_confidence_pct")
    if det_conf is None or float(det_conf) < 50.0:
        gates_failed.append("insufficient_landmark_detection_confidence")

    if gates_failed:
        return None, gates_failed

    assert structural_pct is not None and pos_acc is not None and det_conf is not None
    det_comp_pct = float(landmark_summary.get("marker_detection_completeness_pct") or 0.0)

    score = (
        0.40 * structural_pct
        + 0.30 * float(pos_acc)
        + 0.15 * det_comp_pct
        + 0.15 * float(det_conf)
    )
    return round(float(np.clip(score, 0.0, 100.0)), 2), []


# ---------------------------------------------------------------------------
# 7. Diagnostic image generation (including unassigned detections)
# ---------------------------------------------------------------------------

def generate_diagnostic_image(
    ref_bgr: np.ndarray,
    comp_aligned_bgr: Optional[np.ndarray],
    coverage_valid: np.ndarray,
    ref_seg: SegmentationResult,
    comp_aligned_mask: Optional[np.ndarray],
    reg: RegistrationResult,
    ref_landmarks: Sequence[LandmarkObservation],
    comp_landmarks_aligned: Sequence[LandmarkObservation],
    landmark_summary: Dict[str, Any],
    warnings: Sequence[str],
    out_path: str | Path,
    ref_unassigned_visual: Sequence[LandmarkObservation] = (),
    comp_unassigned_aligned: Sequence[LandmarkObservation] = (),
) -> Tuple[bool, Optional[str]]:
    """Render diagnostic image including unassigned detections and verify cv2.imwrite()."""
    h, w = ref_bgr.shape[:2]

    if reg.reliable and comp_aligned_bgr is not None:
        blended = cv2.addWeighted(ref_bgr, 0.5, comp_aligned_bgr, 0.5, 0.0)
        dimmed = (blended.astype(np.float32) * 0.35).astype(np.uint8)
        canvas = np.where(coverage_valid[:, :, None], blended, dimmed).copy()
    else:
        canvas = (ref_bgr.astype(np.float32) * 0.55).astype(np.uint8)

    if ref_seg.mask is not None and ref_seg.mask.any():
        cnt_ref, _ = cv2.findContours(ref_seg.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnt_ref, -1, (255, 220, 0), 2)

    if reg.reliable and comp_aligned_mask is not None and comp_aligned_mask.any():
        cnt_cmp, _ = cv2.findContours(comp_aligned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnt_cmp, -1, (0, 165, 255), 1)

    missing_set = set(landmark_summary.get("missing_ids", []))
    additional_set = set(landmark_summary.get("additional_ids", []))

    if reg.reliable:
        if landmark_summary.get("mode") == "anonymous_visual":
            for ri, ci in landmark_summary.get("matched_obs_pairs", []):
                if 0 <= ri < len(ref_landmarks) and 0 <= ci < len(comp_landmarks_aligned):
                    p1 = (int(round(ref_landmarks[ri].x)), int(round(ref_landmarks[ri].y)))
                    p2 = (int(round(comp_landmarks_aligned[ci].x)), int(round(comp_landmarks_aligned[ci].y)))
                    cv2.line(canvas, p1, p2, (0, 255, 255), 2)
        elif landmark_summary.get("mode") == "named_calibration":
            ref_map = {lm.id: lm for lm in ref_landmarks if lm.in_bounds}
            cmp_map = {lm.id: lm for lm in comp_landmarks_aligned if lm.in_bounds}
            for m in landmark_summary.get("matches", []):
                r_lm = ref_map.get(m["reference_id"])
                c_lm = cmp_map.get(m["comparison_id"])
                if r_lm and c_lm:
                    p1 = (int(round(r_lm.x)), int(round(r_lm.y)))
                    p2 = (int(round(c_lm.x)), int(round(c_lm.y)))
                    line_col = (0, 255, 255) if m.get("within_tolerance", True) else (0, 120, 255)
                    cv2.line(canvas, p1, p2, line_col, 2)

        for lm in ref_landmarks:
            if not lm.in_bounds:
                continue
            pt = (int(round(lm.x)), int(round(lm.y)))
            if lm.id in missing_set:
                cv2.circle(canvas, pt, 8, (0, 0, 255), 2)
            else:
                cv2.circle(canvas, pt, 6, (0, 255, 0), 2)

        for lm in comp_landmarks_aligned:
            if not lm.in_bounds:
                continue
            pt = (int(round(lm.x)), int(round(lm.y)))
            if lm.id in additional_set:
                cv2.circle(canvas, pt, 8, (255, 0, 255), 2)
            else:
                cv2.circle(canvas, pt, 4, (255, 0, 0), -1)

        # Render aligned unassigned detections distinctly in magenta
        for u in comp_unassigned_aligned:
            if not u.in_bounds:
                continue
            pt = (int(round(u.x)), int(round(u.y)))
            cv2.circle(canvas, pt, 9, (255, 0, 255), 2)
            cv2.putText(canvas, u.id, (pt[0] + 6, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
    else:
        for lm in ref_landmarks:
            if not lm.in_bounds:
                continue
            pt = (int(round(lm.x)), int(round(lm.y)))
            cv2.circle(canvas, pt, 6, (0, 255, 0), 2)
        for u in ref_unassigned_visual:
            if not u.in_bounds:
                continue
            pt = (int(round(u.x)), int(round(u.y)))
            cv2.circle(canvas, pt, 9, (255, 0, 255), 2)

    unassigned_cnt = int(landmark_summary.get("additional_detection_count") or 0)
    banner_h = min(h, 28 + 16 * min(len(warnings) + 1, 5))
    cv2.rectangle(canvas, (0, 0), (w, banner_h), (20, 20, 20), -1)
    status_txt = "REGISTERED" if reg.reliable else "UNREGISTERED"
    cv2.putText(
        canvas,
        f"Status: {status_txt} | RegHeurConf: {reg.heuristic_confidence_pct:.1f}% | UnassignedDots: {unassigned_cnt}",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 0) if reg.reliable else (0, 80, 255),
        1,
        cv2.LINE_AA,
    )
    for idx, w_msg in enumerate(warnings[:3]):
        cv2.putText(
            canvas,
            f"Warn: {w_msg[:95]}",
            (10, 35 + idx * 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )

    target = Path(out_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        written = bool(cv2.imwrite(str(target), canvas))
    except Exception as exc:
        return False, f"Failed writing diagnostic image to {target}: {exc}"

    if not written:
        return False, f"cv2.imwrite returned False when writing diagnostic image to {target}."
    return True, None


# ---------------------------------------------------------------------------
# 8. Orchestration & CLI
# ---------------------------------------------------------------------------

def _error_report(
    status: str,
    errors: List[str],
    warnings: List[str],
    expected_count: int = 33,
    approved_config_meta: Optional[Dict[str, Any]] = None,
    diag_path: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "status": status,
        "evaluation_mode": None,
        "approved_configuration": approved_config_meta,
        "registration": {
            "reliable": False,
            "confidence_pct": 0.0,
            "confidence_is_heuristic": True,
            "method": "orb_ransac_similarity",
            "scale": None,
            "rotation_deg": None,
            "translation_px": None,
            "diagnostics": {},
        },
        "anatomy": {
            "segmentation_reliable": False,
            "confidence_is_heuristic": True,
            "structural_similarity_pct": None,
            "valid_overlap_pct": None,
            "image_coverage_pct": None,
            "anatomy_iou_pct": None,
            "diagnostics": {},
        },
        "landmarks": {
            "expected_count": expected_count,
            "detected_count": 0,
            "reference_detected": 0,
            "comparison_detected": 0,
            "identity_matched_count": None,
            "within_tolerance_count": None,
            "matched": None,
            "missing": None,
            "additional": None,
            "additional_detection_count": None,
            "position_agreement_pct": None,
            "marker_detection_completeness_pct": None,
            "marker_position_accuracy_pct": None,
            "mean_error_px": None,
            "mean_error_normalized": None,
            "details": None,
        },
        "overall_resemblance_pct": None,
        "errors": errors,
        "warnings": warnings,
        "diagnostic_image": diag_path,
    }


def _invalid_input_report(
    errors: List[str],
    warnings: List[str],
    expected_count: int = 33,
    approved_config_meta: Optional[Dict[str, Any]] = None,
    diag_path: Optional[str] = None,
) -> Dict[str, Any]:
    return _error_report(
        status="invalid_input",
        errors=errors,
        warnings=warnings,
        expected_count=expected_count,
        approved_config_meta=approved_config_meta,
        diag_path=diag_path,
    )


def _internal_error_report(
    errors: List[str],
    warnings: List[str],
    expected_count: int = 33,
    approved_config_meta: Optional[Dict[str, Any]] = None,
    diag_path: Optional[str] = None,
) -> Dict[str, Any]:
    return _error_report(
        status="internal_error",
        errors=errors,
        warnings=warnings,
        expected_count=expected_count,
        approved_config_meta=approved_config_meta,
        diag_path=diag_path,
    )


def compare_rodeos_images(
    reference_path: str | Path,
    comparison_path: str | Path,
    approved_config_path: Optional[str | Path] = None,
    reference_manifest_path: Optional[str | Path] = None,
    comparison_manifest_path: Optional[str | Path] = None,
    tolerance_px: float = 12.0,
    require_named_ids: bool = True,
    min_comparison_completeness_pct: float = 50.0,
    diagnostic_path: Optional[str | Path] = "comparison_debug.png",
    config_authority: Optional[RodeOSConfigAuthority] = None,
    signing_secret: Optional[str] = None,
    ref_ground_truth_mask: Optional[np.ndarray] = None,
    comp_ground_truth_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run RodeOS comparison, distinguishing invalid_input from internal_error."""
    cfg_meta: Optional[Dict[str, Any]] = None
    expected_cnt_for_err = len(RODEOS_MARKER_IDS)

    # Phase 1: Input validation
    try:
        if isinstance(tolerance_px, bool) or not math.isfinite(float(tolerance_px)) or float(tolerance_px) <= 0.0:
            return _invalid_input_report(
                errors=[f"Invalid tolerance value ({tolerance_px}); must be a positive finite number."],
                warnings=[],
            )
        tol = float(tolerance_px)

        if (
            isinstance(min_comparison_completeness_pct, bool)
            or not math.isfinite(float(min_comparison_completeness_pct))
            or not (0.0 <= float(min_comparison_completeness_pct) <= 100.0)
        ):
            return _invalid_input_report(
                errors=[
                    f"Invalid min_comparison_completeness_pct ({min_comparison_completeness_pct}); must be finite in [0, 100]."
                ],
                warnings=[],
            )
        min_comp_pct = float(min_comparison_completeness_pct)

        cfg_res = load_approved_marker_config(
            approved_config_path,
            config_authority=config_authority,
            signing_secret=signing_secret,
        )
        cfg_meta = cfg_res.metadata or None
        if not cfg_res.valid:
            return _invalid_input_report(
                errors=cfg_res.errors,
                warnings=[],
                expected_count=0,
                approved_config_meta=cfg_meta,
            )
        expected_ids = cfg_res.expected_ids
        expected_cnt_for_err = len(expected_ids)

        ref_bgr, ref_img_errs = load_image(reference_path, "reference")
        comp_bgr, comp_img_errs = load_image(comparison_path, "comparison")
        img_errors = ref_img_errs + comp_img_errs
        if img_errors or ref_bgr is None or comp_bgr is None:
            return _invalid_input_report(
                errors=img_errors,
                warnings=[],
                expected_count=len(expected_ids),
                approved_config_meta=cfg_meta,
            )

        rh, rw = ref_bgr.shape[:2]
        ch, cw = comp_bgr.shape[:2]

        ref_manifest = parse_landmark_manifest(reference_manifest_path, expected_ids, (rh, rw), "reference")
        comp_manifest = parse_landmark_manifest(comparison_manifest_path, expected_ids, (ch, cw), "comparison")
        manifest_errors = ref_manifest.errors + comp_manifest.errors
        if manifest_errors:
            return _invalid_input_report(
                errors=manifest_errors,
                warnings=ref_manifest.warnings + comp_manifest.warnings,
                expected_count=len(expected_ids),
                approved_config_meta=cfg_meta,
            )
    except Exception as exc:
        return _invalid_input_report(
            errors=[f"Input validation failure: {exc}"],
            warnings=[],
            expected_count=expected_cnt_for_err,
            approved_config_meta=cfg_meta,
        )

    # Phase 2: Processing & evaluation (exceptions become internal_error)
    try:
        ref_marker_mask, ref_confirmed, ref_unconf, ref_unassigned, ref_cnts, ref_lm_warn = resolve_image_landmarks(
            ref_bgr, ref_manifest, "reference"
        )
        comp_marker_mask, comp_confirmed, comp_unconf, comp_unassigned, comp_cnts, comp_lm_warn = resolve_image_landmarks(
            comp_bgr, comp_manifest, "comparison"
        )

        ref_seg = segment_rat_anatomy(ref_bgr, ref_marker_mask, ground_truth_mask=ref_ground_truth_mask)
        comp_seg = segment_rat_anatomy(comp_bgr, comp_marker_mask, ground_truth_mask=comp_ground_truth_mask)
        reg = register_similarity(ref_bgr, comp_bgr, ref_marker_mask, comp_marker_mask, ref_seg, comp_seg)

        eval_mode, mode_warn = determine_evaluation_mode(ref_manifest, comp_manifest)

        warnings: List[str] = []
        warnings.extend(ref_lm_warn)
        warnings.extend(comp_lm_warn)
        warnings.extend(ref_seg.warnings)
        warnings.extend(comp_seg.warnings)
        warnings.extend(reg.warnings)
        warnings.extend(mode_warn)

        seg_both_reliable = bool(ref_seg.reliable and comp_seg.reliable)

        if not reg.reliable or reg.matrix_2x3 is None:
            diag_out: Optional[str] = None
            if diagnostic_path:
                ok_diag, diag_err = generate_diagnostic_image(
                    ref_bgr=ref_bgr,
                    comp_aligned_bgr=None,
                    coverage_valid=np.zeros((rh, rw), dtype=bool),
                    ref_seg=ref_seg,
                    comp_aligned_mask=None,
                    reg=reg,
                    ref_landmarks=ref_confirmed,
                    comp_landmarks_aligned=[],
                    landmark_summary={
                        "missing_ids": [],
                        "additional_ids": [],
                        "matches": [],
                        "mode": eval_mode or "identity_mode_mismatch",
                        "additional_detection_count": len(comp_unassigned),
                    },
                    warnings=warnings,
                    out_path=diagnostic_path,
                    ref_unassigned_visual=ref_unassigned,
                    comp_unassigned_aligned=[],
                )
                if ok_diag:
                    diag_out = str(diagnostic_path)
                elif diag_err:
                    warnings.append(diag_err)

            return {
                "status": "unregistered",
                "evaluation_mode": eval_mode or "identity_mode_mismatch",
                "approved_configuration": cfg_meta,
                "registration": {
                    "reliable": False,
                    "confidence_pct": reg.heuristic_confidence_pct,
                    "confidence_is_heuristic": True,
                    "method": reg.method,
                    "scale": reg.scale,
                    "rotation_deg": reg.rotation_deg,
                    "translation_px": reg.translation_px,
                    "diagnostics": reg.diagnostics,
                },
                "anatomy": {
                    "segmentation_reliable": seg_both_reliable,
                    "confidence_is_heuristic": not (
                        ref_seg.diagnostics.get("confidence_is_heuristic") is False
                        and comp_seg.diagnostics.get("confidence_is_heuristic") is False
                    ),
                    "structural_similarity_pct": None,
                    "valid_overlap_pct": None,
                    "image_coverage_pct": None,
                    "anatomy_iou_pct": None,
                    "diagnostics": {
                        "reference": ref_seg.diagnostics,
                        "comparison": comp_seg.diagnostics,
                    },
                },
                "landmarks": {
                    "expected_count": len(expected_ids),
                    "detected_count": len(comp_confirmed),
                    "reference_detected": len(ref_confirmed),
                    "comparison_detected": len(comp_confirmed),
                    "identity_matched_count": None,
                    "within_tolerance_count": None,
                    "matched": None,
                    "missing": None,
                    "additional": None,
                    "additional_detection_count": len(comp_unassigned),
                    "position_agreement_pct": None,
                    "marker_detection_completeness_pct": None,
                    "marker_position_accuracy_pct": None,
                    "mean_error_px": None,
                    "mean_error_normalized": None,
                    "details": {
                        "mode": eval_mode or "identity_mode_mismatch",
                        "reference_manifest_supplied": ref_manifest.supplied,
                        "comparison_manifest_supplied": comp_manifest.supplied,
                        "reference_counts": ref_cnts,
                        "comparison_counts": comp_cnts,
                        "reference_confirmed_landmarks": [lm.__dict__ for lm in ref_confirmed],
                        "reference_unconfirmed_manifest_landmarks": [lm.__dict__ for lm in ref_unconf],
                        "reference_unassigned_visual_detections": [u.__dict__ for u in ref_unassigned],
                        "comparison_confirmed_landmarks": [lm.__dict__ for lm in comp_confirmed],
                        "comparison_unconfirmed_manifest_landmarks": [lm.__dict__ for lm in comp_unconf],
                        "comparison_unassigned_visual_detections": [u.__dict__ for u in comp_unassigned],
                    },
                },
                "overall_resemblance_pct": None,
                "warnings": warnings,
                "diagnostic_image": diag_out,
            }

        # Registered path
        M = reg.matrix_2x3
        comp_aligned = cv2.warpAffine(
            comp_bgr, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        comp_aligned_mask = cv2.warpAffine(comp_seg.mask, M, (rw, rh), flags=cv2.INTER_NEAREST)
        comp_aligned_marker_mask = cv2.warpAffine(comp_marker_mask, M, (rw, rh), flags=cv2.INTER_NEAREST)

        coverage_valid, img_cov_pct, anat_iou_pct = compute_coverage_and_anatomy_overlap(
            comp_shape_hw=(ch, cw),
            ref_seg=ref_seg,
            comp_aligned_mask=comp_aligned_mask,
            M=M,
        )

        comp_confirmed_aligned: List[LandmarkObservation] = []
        comp_warped_oob: List[LandmarkObservation] = []
        if comp_confirmed:
            pts = np.array([[[lm.x, lm.y]] for lm in comp_confirmed], dtype=np.float32)
            mapped = cv2.transform(pts, M).reshape(-1, 2)
            scale_val = reg.scale if reg.scale is not None else 1.0
            for lm, (mx, my) in zip(comp_confirmed, mapped):
                mx_f, my_f = float(mx), float(my)
                in_ref = (
                    math.isfinite(mx_f)
                    and math.isfinite(my_f)
                    and (0.0 <= mx_f < float(rw))
                    and (0.0 <= my_f < float(rh))
                )
                det_xy = lm.detected_xy if lm.detected_xy is not None else [round(lm.x, 3), round(lm.y, 3)]
                al_xy = [round(mx_f, 3), round(my_f, 3)]
                obs_aligned = LandmarkObservation(
                    id=lm.id,
                    x=mx_f,
                    y=my_f,
                    area=lm.area * (scale_val ** 2),
                    circularity=lm.circularity,
                    confidence=lm.confidence,
                    named=lm.named,
                    low_confidence=lm.low_confidence or (not in_ref),
                    classification=lm.classification,
                    manifest_landmark_present=lm.manifest_landmark_present,
                    visual_marker_confirmed=lm.visual_marker_confirmed and in_ref,
                    in_bounds=in_ref,
                    manifest_xy=lm.manifest_xy,
                    detected_xy=det_xy,
                    aligned_xy=al_xy,
                )
                if in_ref:
                    comp_confirmed_aligned.append(obs_aligned)
                else:
                    warnings.append(
                        f"Aligned comparison landmark '{lm.id}' mapped outside reference frame ({mx_f:.1f}, {my_f:.1f}); excluded from valid matching."
                    )
                    comp_warped_oob.append(obs_aligned)

        comp_unassigned_aligned: List[LandmarkObservation] = []
        comp_unassigned_oob_count = 0
        if comp_unassigned:
            u_pts = np.array([[[u.x, u.y]] for u in comp_unassigned], dtype=np.float32)
            u_mapped = cv2.transform(u_pts, M).reshape(-1, 2)
            scale_val = reg.scale if reg.scale is not None else 1.0
            for u, (ux, uy) in zip(comp_unassigned, u_mapped):
                ux_f, uy_f = float(ux), float(uy)
                in_ref = math.isfinite(ux_f) and math.isfinite(uy_f) and (0.0 <= ux_f < float(rw)) and (0.0 <= uy_f < float(rh))
                if not in_ref:
                    comp_unassigned_oob_count += 1
                    warnings.append(
                        f"Aligned unassigned visual detection '{u.id}' mapped outside reference frame ({ux_f:.1f}, {uy_f:.1f}); counted in additional detections."
                    )
                comp_unassigned_aligned.append(
                    LandmarkObservation(
                        id=u.id,
                        x=ux_f,
                        y=uy_f,
                        area=u.area * (scale_val ** 2),
                        circularity=u.circularity,
                        confidence=u.confidence,
                        named=False,
                        low_confidence=u.low_confidence,
                        classification="unassigned_visual_detection",
                        manifest_landmark_present=False,
                        visual_marker_confirmed=in_ref,
                        in_bounds=in_ref,
                        manifest_xy=None,
                        detected_xy=u.detected_xy,
                        aligned_xy=[round(ux_f, 3), round(uy_f, 3)],
                    )
                )

        structural_pct, valid_anat_pct, struct_warn = compute_structural_similarity(
            ref_bgr=ref_bgr,
            comp_aligned_bgr=comp_aligned,
            ref_seg=ref_seg,
            comp_aligned_mask=comp_aligned_mask,
            ref_marker_mask=ref_marker_mask,
            comp_aligned_marker_mask=comp_aligned_marker_mask,
            coverage_valid=coverage_valid,
        )
        warnings.extend(struct_warn)

        mode_valid = eval_mode is not None
        landmark_details, match_warn = match_landmarks(
            ref_confirmed=ref_confirmed,
            comp_confirmed_aligned=comp_confirmed_aligned,
            ref_unassigned_visual=ref_unassigned,
            comp_unassigned_visual=[u for u in comp_unassigned_aligned if u.in_bounds],
            ref_manifest_counts=ref_cnts,
            comp_manifest_counts=comp_cnts,
            expected_ids=expected_ids,
            rat_bbox_xywh=ref_seg.bbox_xywh,
            tolerance_px=tol,
            mode=eval_mode,
            total_comp_unassigned_count=len(comp_unassigned),
        )
        landmark_details["reference_manifest_counts"] = ref_cnts
        landmark_details["comparison_manifest_counts"] = comp_cnts
        landmark_details["reference_unconfirmed_manifest_landmarks"] = [lm.__dict__ for lm in ref_unconf]
        landmark_details["comparison_unconfirmed_manifest_landmarks"] = [lm.__dict__ for lm in comp_unconf]
        landmark_details["comparison_warped_out_of_bounds_landmarks"] = [lm.__dict__ for lm in comp_warped_oob]
        landmark_details["comparison_unassigned_out_of_bounds_count"] = comp_unassigned_oob_count
        warnings.extend(match_warn)

        manifest_empty_any = bool(ref_manifest.empty or comp_manifest.empty)
        overall_pct, gate_reasons = compute_overall_resemblance(
            reg=reg,
            seg_both_reliable=seg_both_reliable,
            structural_pct=structural_pct,
            valid_anat_pct=valid_anat_pct,
            landmark_summary=landmark_details,
            mode_valid=mode_valid,
            manifest_empty=manifest_empty_any,
            require_named_ids=require_named_ids,
            min_comparison_completeness_pct=min_comp_pct,
        )

        all_metrics_available = (
            mode_valid
            and (not manifest_empty_any)
            and seg_both_reliable
            and (structural_pct is not None)
            and (overall_pct is not None)
            and len(gate_reasons) == 0
        )
        status = "completed" if all_metrics_available else "partial"
        if status == "partial":
            reasons_txt = ", ".join(gate_reasons) if gate_reasons else "one or more evaluation conditions incomplete"
            warnings.append(f"Comparison status is 'partial' ({reasons_txt}).")

        diag_out = None
        if diagnostic_path:
            ok_diag, diag_err = generate_diagnostic_image(
                ref_bgr=ref_bgr,
                comp_aligned_bgr=comp_aligned,
                coverage_valid=coverage_valid,
                ref_seg=ref_seg,
                comp_aligned_mask=comp_aligned_mask,
                reg=reg,
                ref_landmarks=ref_confirmed,
                comp_landmarks_aligned=comp_confirmed_aligned,
                landmark_summary=landmark_details,
                warnings=warnings,
                out_path=diagnostic_path,
                ref_unassigned_visual=ref_unassigned,
                comp_unassigned_aligned=comp_unassigned_aligned,
            )
            if ok_diag:
                diag_out = str(diagnostic_path)
            elif diag_err:
                warnings.append(diag_err)

        return {
            "status": status,
            "evaluation_mode": eval_mode or "identity_mode_mismatch",
            "approved_configuration": cfg_meta,
            "registration": {
                "reliable": reg.reliable,
                "confidence_pct": reg.heuristic_confidence_pct,
                "confidence_is_heuristic": True,
                "method": reg.method,
                "scale": reg.scale,
                "rotation_deg": reg.rotation_deg,
                "translation_px": reg.translation_px,
                "diagnostics": reg.diagnostics,
            },
            "anatomy": {
                "segmentation_reliable": seg_both_reliable,
                "confidence_is_heuristic": not (
                    ref_seg.diagnostics.get("confidence_is_heuristic") is False
                    and comp_seg.diagnostics.get("confidence_is_heuristic") is False
                ),
                "structural_similarity_pct": structural_pct,
                "valid_overlap_pct": valid_anat_pct,
                "image_coverage_pct": img_cov_pct,
                "anatomy_iou_pct": anat_iou_pct,
                "diagnostics": {
                    "reference": ref_seg.diagnostics,
                    "comparison": comp_seg.diagnostics,
                },
            },
            "landmarks": {
                "expected_count": landmark_details["expected_count"],
                "detected_count": landmark_details["detected_count"],
                "reference_detected": landmark_details["reference_detected"],
                "comparison_detected": landmark_details["comparison_detected"],
                "identity_matched_count": landmark_details["identity_matched_count"],
                "within_tolerance_count": landmark_details["within_tolerance_count"],
                "matched": landmark_details["matched_count"],
                "missing": landmark_details["missing_count"],
                "additional": landmark_details["additional_count"],
                "additional_detection_count": landmark_details["additional_detection_count"],
                "position_agreement_pct": landmark_details["position_agreement_pct"],
                "marker_detection_completeness_pct": landmark_details["marker_detection_completeness_pct"],
                "marker_position_accuracy_pct": landmark_details["marker_position_accuracy_pct"],
                "mean_error_px": landmark_details["mean_error_px"],
                "mean_error_normalized": landmark_details["mean_error_normalized"],
                "details": landmark_details,
            },
            "overall_resemblance_pct": overall_pct,
            "warnings": warnings,
            "diagnostic_image": diag_out,
        }
    except Exception as exc:
        return _internal_error_report(
            errors=[f"Internal processing error: {exc}"],
            warnings=[],
            expected_count=expected_cnt_for_err,
            approved_config_meta=cfg_meta,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="RodeOS Image & Landmark Comparison Engine")
    parser.add_argument("reference", help="Path to reference image (PNG/JPG)")
    parser.add_argument("comparison", help="Path to comparison image (PNG/JPG)")
    parser.add_argument("--approved-config", help="Path to RodeOS-approved marker configuration JSON")
    parser.add_argument("--ref-manifest", help="Path to reference landmark manifest JSON")
    parser.add_argument("--comp-manifest", help="Path to comparison landmark manifest JSON")
    parser.add_argument("--tol", type=float, default=12.0, help="Positional tolerance in pixels")
    parser.add_argument(
        "--allow-anonymous-overall",
        action="store_true",
        help="Allow overall score in anonymous_visual mode (default requires named_calibration)",
    )
    parser.add_argument(
        "--min-comp-completeness",
        type=float,
        default=50.0,
        help="Minimum comparison visual coverage %% required for overall score (0-100)",
    )
    parser.add_argument("--out-json", help="Optional path to write JSON report")
    parser.add_argument("--out-diag", default="comparison_debug.png", help="Output path for diagnostic image")
    args = parser.parse_args()

    report = compare_rodeos_images(
        reference_path=args.reference,
        comparison_path=args.comparison,
        approved_config_path=args.approved_config,
        reference_manifest_path=args.ref_manifest,
        comparison_manifest_path=args.comp_manifest,
        tolerance_px=args.tol,
        require_named_ids=not args.allow_anonymous_overall,
        min_comparison_completeness_pct=args.min_comp_completeness,
        diagnostic_path=args.out_diag,
    )

    serialized = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()