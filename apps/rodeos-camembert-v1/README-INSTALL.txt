# RodeOS Camembert — Agent Management Foundation

## Overview

This release adds the foundation for agent management and rodent reference calibration to RodeOS Camembert.

Included capabilities:

- Persistent SQLite records for reference packages and calibration runs.
- ZIP import for five annotated reference views.
- Support for exactly 33 AMBER keypoints.
- Agent registry and Agents workspace in the dashboard.
- Calibration job creation with an explicit `awaiting_worker` state.
- Local runtime status reporting.

**Important:** Creating a calibration job does not mean that Unreal Engine, a genetic algorithm, or a calibration worker has executed it.

## Components

The implementation includes:

- Backend API and database integration.
- Calibration reference-package service.
- Unreal WebSocket communication endpoint.
- Frontend Agents workspace.
- Integration script for the main dashboard.

## Reference package format

A reference package is a ZIP archive containing:

- `manifest.json` at the ZIP root.
- Five annotated reference images.

The manifest must declare exactly 33 keypoints and the following five views:

- `top`
- `front`
- `back`
- `left`
- `right`

Example:

```json
{
  "name": "Adult rat reference set v1",
  "description": "AMBER reference keypoints across five views",
  "keypoint_count": 33,
  "views": {
    "top": "top.jpg",
    "front": "front.jpg",
    "back": "back.jpg",
    "left": "left.jpg",
    "right": "right.jpg"
  }
}
```

The filenames in the manifest must match the image files inside the ZIP archive.

Legacy packages using the previous four-view format (`top`, `front`, `back`, `side`) may be supported for compatibility. New packages should use the five-view format above.

Images are stored unchanged. This milestone does not yet extract keypoint coordinates from the annotations or execute the genetic algorithm.

## Installation

The source files are part of the RodeOS repository under:

`apps/rodeos-camembert-v1/`

The dashboard integration script is:

`apps/rodeos-camembert-v1/integrate_app.py`

Run the integration script from the RodeOS repository root only when integrating into an unmodified compatible version of `App.tsx`:

```bash
python apps/rodeos-camembert-v1/integrate_app.py
```

The script uses anchor checks and stops if the expected source structure is not found. Do not rerun it on an already integrated dashboard.

## API key

Set `RODEOS_API_KEY` in the backend environment.

Enter the configured API key in the Agents workspace before performing protected operations such as importing a reference package or creating a calibration run.

## Security and execution status

The implementation includes ZIP path traversal checks and local data-directory storage.

Calibration job creation persists a job with the `awaiting_worker` status.

The following execution components still need to be implemented and connected:

- A real calibration worker.
- Unreal PoseableMesh evaluation.
- Green-marker detection.
- Image-registration logic.
- Genetic algorithm execution.

The current implementation must not be interpreted as having completed those operations merely because a job was accepted or stored.

## Current milestone

This milestone establishes the application, API, persistence, reference-package format, and agent-management foundation for the AMBER calibration workflow.

The next milestone is connecting the actual calibration worker to the Unreal simulation and validating the resulting 33-keypoint calibration.