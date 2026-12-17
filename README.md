# RodeOS

**The Open-Source Operating System for Biological Simulation**

RodeOS is an open-source platform connecting experimental data, biological simulation environments, AI agents, and phenotype detection. Our mission is to create an interoperable infrastructure that enables researchers and developers to reproduce biological scenarios, simulate phenotypic outcomes, and train more reliable detection systems.

## The Vision

**From Real Experiments to Simulation and Back.**

RodeOS establishes a continuous loop between:
- **Observe** - Capture and structure experimental observations.
- **Simulate** - Reproduce biological scenarios in virtual environments.
- **Train** - Develop and validate AI models using real and synthetic data.
- **Validate** - Compare simulated outcomes against experimental evidence.

## Core Architecture

- **Coordinators** - Orchestrate experiments and simulation workflows.
- **Assays** - Define experimental protocols and conditions.
- **Observations** - Measured biological events and phenotypes.
- **Arguments** - Manage parameters, hypotheses, and simulation inputs.
- **Flows** - Connect the components into reproducible workflows.

## Technology

RodeOS integrates:
- **Unreal Engine-based biological simulation (`RodeOSsim`)** - C++ and Blueprint simulation environment (`ARatLandmarkTracker`, skeletal rigs, and marker orchestration) built on Unreal Engine 5.9 (`RodeOS.uproject`).
- **Computer vision and machine learning** - DeepLabCut pose estimation using the Windows `rodeos-analysis` environment with PyTorch `2.5.1+cu121` and DeepLabCut `3.0.2`, alongside SLEAP `1.6.6` in its separate Windows `sleap` environment.
- **Experimental data management** - Standardized pose and observation outputs (`.h5`, `.csv`, raw datasets) and project configuration (`config.yaml`).
- **Autonomous agents** - FastAPI command and analysis service (`run_api.bat` on `http://127.0.0.1:8001` with `/health`, `/analyze`, `/image-info`, `/poll`, `/markers`, and `/markers/reset`) and mock bridge (`mock_unreal_bridge.py` on `http://127.0.0.1:8002`) driving `rodeos_landmark_loop` and `test_marker_step.py`.
- **Open interfaces for research equipment and software** - ZED stereo depth camera telemetry and Unreal Engine polling bridges.

## Environment & Setup Tutorial

### 1. Prerequisites

- Windows 10/11 with an NVIDIA GPU and up-to-date Windows NVIDIA drivers.
- Anaconda or Miniconda installed on Windows.
- Git for Windows (with Git LFS for large 3D assets).
- Unreal Engine 5.9 installed at `C:\Program Files\Epic Games\UE_5.9` and Visual Studio 2022 (`MSVC` + Windows SDK) for compiling `RodeOSEditor`.

Verify GPU visibility before setting up ML packages:

```bat
nvidia-smi
```

### 2. Create and Verify the `rodeos-analysis` Conda Environment

Run the following in **Anaconda Prompt** (skip `conda create` if `rodeos-analysis` already exists):

```bat
conda create -n rodeos-analysis python=3.10.22 -y
conda activate rodeos-analysis
python --version
```

Install CUDA-enabled PyTorch (`2.5.1+cu121`), DeepLabCut (`3.0.2`), and the FastAPI/Uvicorn service dependencies:

```bat
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install deeplabcut==3.0.2
pip install fastapi uvicorn
```

Verify imports and GPU availability:

```bat
python -c "import torch, deeplabcut, fastapi, uvicorn, pydantic, numpy, PIL; print('PyTorch:', torch.__version__); print('DeepLabCut:', deeplabcut.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected'); print('All imports successful')"
```

### 3. Optional Isolated Environments (`sleap`)

Keep conflicting computer-vision stacks in separate Windows environments rather than mixing them into `rodeos-analysis`:

- **AMBER / DeepLabCut (`rodeos-analysis`)** - The Windows environment for DeepLabCut pose estimation and AMBER-related project workflows. Python `3.10.22`, PyTorch `2.5.1+cu121`, and DeepLabCut `3.0.2`.
- **AMBER DAM project and existing model checkpoints** - Maintained under `tools/AMBER-pipeline/dam-single-animal-Hannah-2022-05-26`. The existing DAM checkpoints use the legacy TensorFlow model format and are retained as project assets; their compatibility with the current Windows DeepLabCut environment has not yet been established.
- **SLEAP (`sleap`)** - Python `3.11.18`, `numpy==1.26.4`, `pyside6==6.6.1`, `sleap==1.6.6` with Windows Qt/DLL activation and deactivation hooks under `etc\conda\activate.d` and `etc\conda\deactivate.d`.

Separate environments prevent dependency conflicts between computer-vision frameworks.

### 4. Clone and Build `RodeOSsim` for Unreal Engine 5.9

Ensure `RodeOS.uproject` uses `"EngineAssociation": "5.9"` and `Source/RodeOS.Target.cs` + `Source/RodeOSEditor.Target.cs` target `BuildSettingsVersion.V8` (`IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_9` where applicable).

If upgrading from a prior build or engine version, close `UnrealEditor.exe` and `UnrealBuildTool.exe`, clear stale `Binaries` and `Intermediate` folders, compile `RodeOSEditor`, and launch `RodeOS.uproject`:

```bat
taskkill /f /im UnrealEditor.exe 2>nul
taskkill /f /im UnrealBuildTool.exe 2>nul
rmdir /s /q "C:\Users\zaukt\Projects\RodeOSsim\Binaries" 2>nul
rmdir /s /q "C:\Users\zaukt\Projects\RodeOSsim\Intermediate" 2>nul
rmdir /s /q "C:\Users\zaukt\Projects\RodeOSsim\Plugins\RodeOSDLC_plugin\Binaries" 2>nul
rmdir /s /q "C:\Users\zaukt\Projects\RodeOSsim\Plugins\RodeOSDLC_plugin\Intermediate" 2>nul
"C:\Program Files\Epic Games\UE_5.9\Engine\Binaries\DotNET\UnrealBuildTool\UnrealBuildTool.exe" RodeOSEditor Win64 Development -Project="C:\Users\zaukt\Projects\RodeOSsim\RodeOS.uproject" -WaitMutex -FromMsBuild
start "" "C:\Program Files\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor.exe" "C:\Users\zaukt\Projects\RodeOSsim\RodeOS.uproject"
```

### 5. Run the Landmark Loop, Bridge, and Live PIE Test

1. Start the mock Unreal bridge on port `8002` in an Anaconda Prompt (`rodeos-analysis`):

```bat
cd /d C:\Users\zaukt\Projects\rodeos\src\rodeos_landmark_loop
python mock_unreal_bridge.py
```

2. Start the FastAPI command/analysis server on port `8001` (`run_api.bat`), then reset both services to baseline:

```bat
curl -s -X POST http://127.0.0.1:8001/markers/reset
curl -s -X POST http://127.0.0.1:8002/reset
curl -s http://127.0.0.1:8001/markers
curl -s http://127.0.0.1:8001/poll
```

3. In Unreal Editor 5.9, verify `ARatLandmarkTracker` has `bEnableAgentPolling` enabled and `CommandServerBaseUrl` set to `http://127.0.0.1:8001`, open **Window -> Output Log** filtered to `RAT TRACKER`, and start **Play (PIE)**.

4. Run a step test and inspect `/poll`:

```bat
cd /d C:\Users\zaukt\Projects\rodeos\src\rodeos_landmark_loop
python test_marker_step.py
curl -s http://127.0.0.1:8001/poll
```

## Open Source

RodeOS is being developed as an open-source infrastructure for the biological research community. We welcome researchers, developers, equipment vendors, and academic institutions to contribute.

## Project Status

Early development - architecture, DeepLabCut integration, Unreal Engine 5.9 simulation build, and live marker polling proof-of-concept phase.

**RodeOS Foundation** - Building the infrastructure for reproducible biological simulation.

## AMBER Reference Package: Upload Tutorial

RodeOS Camembert supports uploading an AMBER reference package for the 33-keypoint rodent calibration workflow.

The ready-to-use example is `examples/amber-reference-v1.zip`.

### 1. Package structure

The ZIP must contain these six files at its root, without an enclosing folder:

```text
amber-reference-v1.zip
├── manifest.json
├── top.jpg
├── front.jpg
├── back.jpg
├── left.jpg
└── right.jpg
```

The manifest must define exactly 33 keypoints and all five views:

```json
{
  "name": "Adult rat reference set v1",
  "description": "AMBER 33-keypoint reference images",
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

Filenames must match the archive entries exactly.

### 2. Inspect the example

From the repository root:

```bash
unzip -t examples/amber-reference-v1.zip
unzip -l examples/amber-reference-v1.zip
unzip -p examples/amber-reference-v1.zip manifest.json
```

### 3. Start Camembert

Follow `apps/rodeos-camembert-v1/README-INSTALL.txt`.

The local services should be available at:

- Backend: `http://127.0.0.1:8001`
- Dashboard: `http://127.0.0.1:5173`

Keep both services running.

### 4. Upload the package

Enter your local API key in Git Bash:

```bash
read -rsp "Enter RODEOS_API_KEY: " RODEOS_API_KEY
printf '\n'
```

Upload the ZIP:

```bash
curl --fail-with-body -X POST \
  "http://127.0.0.1:8001/api/v1/calibration/reference-packages/upload?filename=amber-reference-v1.zip" \
  -H "Content-Type: application/zip" \
  -H "X-API-Key: ${RODEOS_API_KEY}" \
  --data-binary "@examples/amber-reference-v1.zip"
```

Clear the key from the shell:

```bash
unset RODEOS_API_KEY
```

### 5. Verify the upload

Open `http://127.0.0.1:5173`, navigate to **Agents → Calibration**, and verify:

- Package name: `Adult rat reference set v1`
- Keypoint count: 33
- Views: top, front, back, left, right

### 6. Runtime limitation

Uploading registers the reference package. It does not execute the genetic algorithm or train a landmark detector. Actual calibration requires the calibration worker and simulation evaluator to be connected and available.

## VectorWorld: An Evolving Computational World Engine

VectorWorld is a native computational engine within RodeOS. It provides a framework for representing entities, relationships, multidimensional states, and system dynamics as computational worlds.

Its long-term objective is to enable agents to discover and evolve the mathematical structures governing relationships between entities, rather than relying on a permanently predefined relationship model.

A VectorWorld can begin with a simple seed structure, such as two entities and an arbitrary connection. This initial structure is only a starting point. The architecture is intended to allow agents to propose, test, modify, and replace entities, relationships, and mathematical models as the world evolves.

### Core Concepts

- **Entities** - Objects or components within a computational world, represented through vector-based features and state.
- **Relations** - Explicit connections between entities.
- **Vector Layer** - Provides vector-based representations and operations for entities and their relationships.
- **Lattice and Dynamics** - Structured state spaces, transition rules, and computational gates.
- **Reversible Kernel** - Executes forward state transitions and supports reverse operations.
- **World Runtime** - Creates and manages individual computational worlds and coordinates their components.
- **World Evolution** - Records structural changes and maintains versioned world snapshots.
- **Hypotheses** - Represents candidate explanations, structures, or models that can be evaluated and evolved.
- **Agent Experiments** - Provides isolated experimental environments for testing proposed changes.
- **Experiment Comparison** - Compares experimental outcomes using explicitly defined metrics.

### Computational Architecture

VectorWorld currently contains several complementary layers:

1. **Vector and Entity Layer** - Represents entities and their explicit relationships.
2. **Lattice and Reversible Dynamics** - Provides state transitions and forward/reverse kernel operations.
3. **World Evolution Layer** - Maintains versioned snapshots and supports structural changes, including entity and relation creation, updates, and removal.
4. **Hypothesis Layer** - Maintains hypotheses, their statuses, and associated evolution events.
5. **Experiment Layer** - Creates isolated experiments from historical world snapshots.
6. **Comparison Layer** - Evaluates and compares completed experiments against a baseline using defined metrics.
7. **Temporal Observation Layer** - Exposes structured, read-only observations derived from versioned world evolution history for use by agents.

These layers are deliberately separated. Structural evolution of a world and reversible execution of the computational kernel are different operations. Restoring an earlier world version is a history operation; it does not imply that every structural mutation has a mathematical inverse.

### Evolution and Discovery Direction

The central research direction is to make relationships emerge from the evolving structure and history of the world.

Potential sources of information for discovering relationships include:

- Entity vectors and their positions in the computational space.
- Historical positions and state changes.
- Previous and current relationships.
- The histories of connected entities.
- Patterns across multiple entities and their interactions.

The system should not depend on a permanently hardcoded mapping between vector dimensions and relationship types. Agents should be able to propose alternative structures and candidate mathematical models.

The intended evolution cycle is:

1. Create an initial seed world.
2. Observe its current state and historical record.
3. Propose changes to entities, vectors, relationships, or mathematical rules.
4. Generate candidate variations.
5. Evaluate candidates in isolated experiments.
6. Compare outcomes using explicit validation metrics.
7. Preserve successful versions and their provenance.
8. Repeat the process as new evidence becomes available.

This is the intended direction, not a claim that the complete autonomous discovery cycle is already operational.

### Current Implementation

The current Python implementation is located in:

`apps/rodeos-camembert-v1/backend/vectorworld/`

The main modules include:

- `state.py` - Core computational state.
- `lattice.py` - Lattice representation.
- `gates.py` - Computational gates.
- `rule3.py` - Rule 3 implementation.
- `engine.py` - Reversible kernel.
- `vector_layer.py` - Vector entities and relations.
- `evolution.py` - World snapshots, evolution events, and structural history.
- `hypotheses.py` - Hypothesis definitions, registry, and status management.
- `hypothesis_evolution.py` - Hypothesis evolution management.
- `experiments.py` - Experiment results, isolated experiment execution, and sandbox.
- `comparison.py` - Metric definitions, metric values, experiment comparisons, and comparison engine.
- `temporal_history.py` - Historical records and temporal queries over world evolution.
- `temporal_observation.py` - Read-only structured observations of entity histories, neighborhoods, and world timelines.

The public API is exposed through the package's `vectorworld/__init__.py`.

### Experiment Isolation and Comparison

Experiments can be initialized from historical world snapshots. Each experiment operates on an isolated copy, allowing proposed changes to be tested without directly modifying the source world.

The comparison engine supports:

- Explicit metric definitions.
- Higher-is-better, lower-is-better, and neutral metric directions.
- Comparison of completed experiments from the same world and source version.
- Difference calculations relative to a baseline experiment.

The comparison layer does not impose a universal fitness function, automatically rank every candidate, or promote experimental results into the source world. These decisions require explicit validation policies and future orchestration.

### RodeOS API Integration

VectorWorld is exposed through the RodeOS backend as a native API capability.

Current endpoints include:

- `POST /api/v1/vectorworld/worlds` - Create a world.
- `GET /api/v1/vectorworld/worlds/{world_id}` - Retrieve world information.
- `POST /api/v1/vectorworld/worlds/{world_id}/entities` - Add an entity.
- `POST /api/v1/vectorworld/worlds/{world_id}/relations` - Add a relation.
- `POST /api/v1/vectorworld/worlds/{world_id}/kernel/step` - Execute a forward kernel step.
- `POST /api/v1/vectorworld/worlds/{world_id}/kernel/reverse` - Execute a reverse kernel operation.

World creation currently integrates with existing RodeOS Assays and supports the `preclinical_simulated` biological space.

VectorWorld is an independent RodeOS capability. It does not require a proprietary orchestration layer.

### Agent Runtime

RodeOS provides an Agent Runtime as the execution and management boundary for agents operating on RodeOS capabilities, including VectorWorld.

The Camembert Dashboard is the single user-facing workspace for working with RodeOS and its agents. Users should not need a separate agent interface.

The Agent Runtime currently provides:

- Agent definitions and role configuration.
- Agent instance registration.
- Run creation and run-status inspection.
- A local Ollama runtime for model-backed agent execution.
- Run provenance, including model and execution metadata.

Current API endpoints:

- `GET /api/v1/agent-runtime/definitions`
- `POST /api/v1/agent-runtime/definitions`
- `GET /api/v1/agent-runtime/instances`
- `POST /api/v1/agent-runtime/instances`
- `POST /api/v1/agent-runtime/runs`
- `GET /api/v1/agent-runtime/runs`
- `GET /api/v1/agent-runtime/runs/{run_id}`

The currently implemented execution target is `local_ollama`. The `external` and `managed_remote` runtime types are reserved for future implementations and do not yet provide remote execution.

Models interact with VectorWorld through agents. The Agent Runtime is the abstraction boundary between model runtimes and RodeOS computational capabilities.

Agent definitions and run history are currently held in process memory. Runs are synchronous, and persistent run storage, agent-to-agent coordination, cancellation, and remote execution remain future work.

This Agent Runtime is separate from the AMBER/DLC calibration service and does not replace or modify its calibration workflows.

### Current Validation Status

At this development checkpoint:

- The full backend test suite passes: **88 tests passed**.
- Tests cover the computational foundation, runtime, world evolution, hypothesis management, experiment isolation, comparison logic, and API integration.
- Experiment isolation and comparison have dedicated unit and integration tests.

The test suite validates the current software behavior. It does not establish that the underlying mathematical framework is complete or that the engine is already a biologically validated predictive model.

### Current Limitations

The following capabilities remain future development work:

- Persistent storage of world sessions and evolution history.
- Complete temporal histories for individual entities and relationships.
- Autonomous discovery of mathematical relationships from vector and historical data.
- Agent-driven generation and mutation of candidate mathematical models.
- Genetic search and Coordinator orchestration across experiments.
- Explicit validation and promotion policies for candidate world versions.
- Deeper mathematical integration between the vector, relationship, and lattice layers.

The current runtime uses process-local world sessions. In-memory state is not guaranteed to survive a backend restart.

TemporalHistory and TemporalObservation provide access to recorded world evolution and structured historical observations, but they do not provide independent durable storage. Their data remains subject to the lifecycle of the in-memory world session.

### Long-Term Direction

VectorWorld is intended to become a general evolving computational substrate for RodeOS.

Its purpose is not simply to execute predefined simulations. It is to provide an environment in which agents can construct, explore, modify, test, and evolve computational worlds while preserving their history and experimental provenance.

The initial world structure may be arbitrary. Its future structure should increasingly reflect what the system discovers through observation, experimentation, and validation.

### Running Tests

From the backend directory:

```bat
cd /d C:\Users\zaukt\Projects\rodeos\apps\rodeos-camembert-v1\backend
.venv\Scripts\python.exe -m pytest -q
```