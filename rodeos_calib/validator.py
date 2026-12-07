from __future__ import annotations

import hashlib
import hmac
import json
import math
from typing import Any, Dict, List, Set, Tuple

EXPECTED_MARKER_IDS: Tuple[str, ...] = tuple(f"marker_{i:02d}" for i in range(33))
EXPECTED_MARKER_SET: Set[str] = set(EXPECTED_MARKER_IDS)


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _validate_vec3(val: Any, name: str, allow_nonpositive: bool = False) -> Tuple[bool, List[float], str]:
    if not isinstance(val, list) or len(val) != 3:
        return False, [], f"{name} must be a 3-element list."
    out: List[float] = []
    for idx, elem in enumerate(val):
        if not _is_finite_number(elem):
            return False, [], f"{name}[{idx}] must be a finite number."
        fval = float(elem)
        if not allow_nonpositive and fval <= 0.0:
            return False, [], f"{name}[{idx}] must be positive (got {fval})."
        out.append(fval)
    return True, out, ""


def _validate_transform_dict(t: Any, name: str) -> Tuple[bool, str]:
    if not isinstance(t, dict):
        return False, f"{name} must be an object."
    ok_p, _, err_p = _validate_vec3(t.get("position_cm"), f"{name}.position_cm", allow_nonpositive=True)
    if not ok_p:
        return False, err_p
    ok_r, _, err_r = _validate_vec3(t.get("rotation_deg"), f"{name}.rotation_deg", allow_nonpositive=True)
    if not ok_r:
        return False, err_r
    ok_s, _, err_s = _validate_vec3(t.get("scale"), f"{name}.scale", allow_nonpositive=False)
    if not ok_s:
        return False, err_s
    return True, ""


def validate_rig_configuration(config: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate canonical rig configuration containing all 33 unique markers marker_00..marker_32."""
    errors: List[str] = []
    if not isinstance(config, dict):
        return False, ["Configuration payload must be a JSON object."]

    for req_key in ("genome_id", "calibration_id", "reference_pose_id", "rig", "coordinate_convention", "markers"):
        if req_key not in config:
            errors.append(f"Missing required configuration field '{req_key}'.")

    if errors:
        return False, errors

    for str_key in ("genome_id", "calibration_id", "reference_pose_id"):
        if not isinstance(config[str_key], str) or not config[str_key].strip():
            errors.append(f"Field '{str_key}' must be a non-empty string.")

    rig = config["rig"]
    if not isinstance(rig, dict):
        errors.append("Field 'rig' must be an object.")
    else:
        for r_key in ("actor_name", "mesh_component", "rig_asset_version"):
            if not isinstance(rig.get(r_key), str) or not rig.get(r_key).strip():
                errors.append(f"Field 'rig.{r_key}' must be a non-empty string.")
        if not _is_finite_number(rig.get("bone_count")) or int(rig["bone_count"]) <= 0:
            errors.append("Field 'rig.bone_count' must be a positive integer.")

    coord = config["coordinate_convention"]
    if not isinstance(coord, dict):
        errors.append("Field 'coordinate_convention' must be an object.")
    else:
        if coord.get("local_frame_convention") != "assigned_bone_local":
            errors.append("coordinate_convention.local_frame_convention must be 'assigned_bone_local'.")

    markers = config["markers"]
    if not isinstance(markers, list) or len(markers) != 33:
        return False, errors + [f"Expected exactly 33 markers, got {len(markers) if isinstance(markers, list) else 'non-list'}."]

    seen_ids: Set[str] = set()
    for idx, m in enumerate(markers):
        if not isinstance(m, dict):
            errors.append(f"markers[{idx}] must be an object.")
            continue
        mid = m.get("marker_id")
        if not isinstance(mid, str) or mid not in EXPECTED_MARKER_SET:
            errors.append(f"markers[{idx}] invalid or unknown marker_id: {mid!r}.")
            continue
        if mid in seen_ids:
            errors.append(f"Duplicate marker_id '{mid}' in configuration.")
            continue
        seen_ids.add(mid)

        bone = m.get("assigned_bone")
        if not isinstance(bone, str) or not bone.strip():
            errors.append(f"Marker '{mid}' missing non-empty 'assigned_bone'.")
        if m.get("local_frame") != "assigned_bone_local":
            errors.append(f"Marker '{mid}' must declare local_frame='assigned_bone_local'.")

        ok_t, err_t = _validate_transform_dict(m.get("assigned_bone_local"), f"markers[{mid}].assigned_bone_local")
        if not ok_t:
            errors.append(err_t)

    if seen_ids != EXPECTED_MARKER_SET:
        missing = sorted(EXPECTED_MARKER_SET - seen_ids)
        extra = sorted(seen_ids - EXPECTED_MARKER_SET)
        errors.append(f"Marker set mismatch. Missing={missing}, Extra={extra}.")

    return len(errors) == 0, errors


def canonical_configuration_hash(config: Dict[str, Any]) -> str:
    """Compute strict canonical SHA-256 hash over validated rig configuration (allow_nan=False)."""
    ok, errs = validate_rig_configuration(config)
    if not ok:
        raise ValueError(f"Cannot hash invalid configuration: {'; '.join(errs)}")

    canonical_obj = {
        "genome_id": config["genome_id"].strip(),
        "calibration_id": config["calibration_id"].strip(),
        "reference_pose_id": config["reference_pose_id"].strip(),
        "rig": {
            "actor_name": config["rig"]["actor_name"].strip(),
            "mesh_component": config["rig"]["mesh_component"].strip(),
            "rig_asset_version": config["rig"]["rig_asset_version"].strip(),
            "bone_count": int(config["rig"]["bone_count"]),
        },
        "coordinate_convention": config["coordinate_convention"],
        "markers": sorted(config["markers"], key=lambda item: item["marker_id"]),
    }
    encoded = json.dumps(
        canonical_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def validate_correction_proposal(
    proposal: Dict[str, Any],
    active_configuration: Dict[str, Any],
    active_rig_bones: Set[str],
    max_step_cm: float,
    seen_idempotency_keys: Set[str],
    region_max_step_cm: Dict[str, float] | None = None,
) -> Tuple[bool, List[str], List[str], List[Dict[str, str]]]:
    """Validate proposal without mutating/consuming idempotency keys on rejected proposals.

    Returns `(is_valid, proposal_errors, accepted_marker_ids, rejected_markers)`.
    """
    errors: List[str] = []
    accepted_ids: List[str] = []
    rejected_markers: List[Dict[str, str]] = []

    if not _is_finite_number(max_step_cm) or float(max_step_cm) <= 0.0:
        return False, [f"Invalid max_step_cm={max_step_cm!r}; must be a positive finite number."], [], []
    max_step = float(max_step_cm)

    ok_cfg, cfg_errs = validate_rig_configuration(active_configuration)
    if not ok_cfg:
        return False, [f"Active configuration invalid: {'; '.join(cfg_errs)}"], [], []

    active_hash = canonical_configuration_hash(active_configuration)
    active_rig_version = active_configuration["rig"]["rig_asset_version"].strip()
    active_markers_by_id = {m["marker_id"]: m for m in active_configuration["markers"]}

    if not isinstance(proposal, dict):
        return False, ["Proposal must be a JSON object."], [], []

    if proposal.get("status") != "proposed":
        errors.append("Proposal status must be 'proposed'.")

    for req_str in ("proposal_id", "capture_bundle_id", "genome_id", "calibration_id", "base_configuration_hash", "target_configuration_hash", "idempotency_key"):
        if not isinstance(proposal.get(req_str), str) or not proposal[req_str].strip():
            errors.append(f"Proposal missing non-empty string field '{req_str}'.")

    if proposal.get("genome_id") != active_configuration["genome_id"] or proposal.get("calibration_id") != active_configuration["calibration_id"]:
        errors.append("Proposal genome_id or calibration_id does not match active configuration.")

    if not hmac.compare_digest(str(proposal.get("base_configuration_hash", "")), active_hash):
        errors.append("Stale proposal: base_configuration_hash does not match active configuration hash.")

    if proposal.get("rig_asset_version") != active_rig_version:
        errors.append(f"Rig asset version mismatch (proposal={proposal.get('rig_asset_version')!r}, active={active_rig_version!r}).")

    idem_key = str(proposal.get("idempotency_key", "")).strip()
    if idem_key and idem_key in seen_idempotency_keys:
        errors.append(f"Idempotency key '{idem_key}' has already been consumed.")

    corrections = proposal.get("corrections")
    if not isinstance(corrections, list) or len(corrections) != 33:
        errors.append(f"Proposal must contain 33 marker entries, got {len(corrections) if isinstance(corrections, list) else 'non-list'}.")
        return False, errors, [], []

    proposed_markers_for_target: List[Dict[str, Any]] = []
    seen_corr_ids: Set[str] = set()

    for idx, item in enumerate(corrections):
        if not isinstance(item, dict):
            errors.append(f"corrections[{idx}] must be an object.")
            continue
        mid = item.get("marker_id")
        if not isinstance(mid, str) or mid not in EXPECTED_MARKER_SET:
            errors.append(f"corrections[{idx}] unknown or invalid marker_id: {mid!r}.")
            continue
        if mid in seen_corr_ids:
            errors.append(f"Duplicate marker_id '{mid}' in proposal corrections.")
            rejected_markers.append({"marker_id": mid, "reason": "duplicate_marker_id"})
            continue
        seen_corr_ids.add(mid)

        base_marker = active_markers_by_id[mid]
        assigned_bone = item.get("assigned_bone")
        if not isinstance(assigned_bone, str) or not assigned_bone.strip():
            rejected_markers.append({"marker_id": mid, "reason": "missing_assigned_bone"})
            continue
        assigned_bone = assigned_bone.strip()
        if assigned_bone != base_marker["assigned_bone"]:
            rejected_markers.append({"marker_id": mid, "reason": "assigned_bone_mismatch_with_active_config"})
            continue
        if assigned_bone not in active_rig_bones:
            rejected_markers.append({"marker_id": mid, "reason": f"assigned_bone_not_on_rig:{assigned_bone}"})
            continue
        if item.get("local_frame") != "assigned_bone_local":
            rejected_markers.append({"marker_id": mid, "reason": "invalid_local_frame_convention"})
            continue

        ok_prop, prop_err = _validate_transform_dict(item.get("proposed_assigned_bone_local"), f"corrections[{mid}].proposed_assigned_bone_local")
        if not ok_prop:
            rejected_markers.append({"marker_id": mid, "reason": f"invalid_proposed_transform:{prop_err}"})
            continue

        ok_delta, delta_vec, delta_err = _validate_vec3(item.get("proposed_delta_world_cm"), f"corrections[{mid}].proposed_delta_world_cm", allow_nonpositive=True)
        if not ok_delta:
            rejected_markers.append({"marker_id": mid, "reason": f"invalid_delta_world_cm:{delta_err}"})
            continue

        step_mag = float(math.sqrt(sum(c * c for c in delta_vec)))
        region = str(item.get("anatomical_region", base_marker.get("anatomical_region", "default")))
        region_cap = max_step
        if region_max_step_cm and region in region_max_step_cm:
            cap_val = region_max_step_cm[region]
            if not _is_finite_number(cap_val) or float(cap_val) <= 0.0:
                errors.append(f"Invalid region_max_step_cm for region '{region}'.")
                rejected_markers.append({"marker_id": mid, "reason": "invalid_region_limit"})
                continue
            region_cap = min(max_step, float(cap_val))

        if step_mag > region_cap:
            rejected_markers.append({"marker_id": mid, "reason": f"step_exceeds_limit ({step_mag:.4f} > {region_cap:.4f})"})
            continue

        accepted_ids.append(mid)
        updated_m = dict(base_marker)
        updated_m["assigned_bone_local"] = item["proposed_assigned_bone_local"]
        proposed_markers_for_target.append(updated_m)

    if seen_corr_ids != EXPECTED_MARKER_SET:
        missing = sorted(EXPECTED_MARKER_SET - seen_corr_ids)
        errors.append(f"Proposal missing required marker IDs: {missing}.")

    if len(proposed_markers_for_target) == 33 and not errors:
        target_cfg = dict(active_configuration)
        target_cfg["markers"] = proposed_markers_for_target
        computed_target_hash = canonical_configuration_hash(target_cfg)
        if not hmac.compare_digest(str(proposal["target_configuration_hash"]), computed_target_hash):
            errors.append(
                f"target_configuration_hash mismatch (proposal={proposal['target_configuration_hash']}, computed={computed_target_hash})."
            )

    is_valid = (len(errors) == 0) and (len(accepted_ids) == 33) and (len(rejected_markers) == 0)
    return is_valid, errors, accepted_ids, rejected_markers