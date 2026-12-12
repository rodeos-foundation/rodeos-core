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
- **Computer vision and machine learning** - DeepLabCut pose estimation (`rodeos-analysis` with PyTorch `2.5.1+cu121` and DeepLabCut `3.0.2` on Windows, plus legacy TensorFlow `2.15.1` / DLC `2.3.0` workflows in WSL2/Ubuntu `amber` and SLEAP `1.6.6` in `sleap`).
- **Experimental data management** - Standardized pose and observation outputs (`.h5`, `.csv`, raw datasets) and project configuration (`config.yaml`).
- **Autonomous agents** - FastAPI command and analysis service (`run_api.bat` on `http://127.0.0.1:8001` with `/health`, `/analyze`, `/image-info`, `/poll`, `/markers`, and `/markers/reset`) and mock bridge (`mock_unreal_bridge.py` on `http://127.0.0.1:8002`) driving `rodeos_landmark_loop` and `test_marker_step.py`.
- **Open interfaces for research equipment and software** - ZED stereo depth camera telemetry and Unreal Engine polling bridges.

## Environment & Setup Tutorial

### 1. Prerequisites

- Windows 10/11 with an NVIDIA GPU and up-to-date Windows NVIDIA drivers.
- Anaconda or Miniconda installed (and WSL2 + Ubuntu if using legacy TensorFlow/AMBER workflows).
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
pip install torch==2.5.1 torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
pip install deeplabcut==3.0.2
pip install fastapi uvicorn
```

Verify imports and GPU availability:

```bat
python -c "import torch, deeplabcut, fastapi, uvicorn, pydantic, numpy, PIL; print('PyTorch:', torch.__version__); print('DeepLabCut:', deeplabcut.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected'); print('All imports successful')"
```

### 3. Optional Isolated Environments (`sleap` and WSL2 `amber`)

Keep conflicting stacks in separate environments rather than mixing them into `rodeos-analysis`:

- **SLEAP (`sleap`)** - Python `3.11.18`, `numpy==1.26.4`, `pyside6==6.6.1`, `sleap==1.6.6` with Windows Qt/DLL activation and deactivation hooks under `etc\conda\activate.d` and `etc\conda\deactivate.d`.
- **Legacy TensorFlow / AMBER (`amber` in WSL2 Ubuntu)** - Python `3.10`, `deeplabcut==2.3.0`, `tensorflow==2.15.1`, `tf-keras==2.15.0`, `numpy==1.26.4`, `opencv-python==4.11.0.86` with process-local `tf_keras.legacy_tf_layers` aliasing when running legacy TF models.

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
curl -s -X POST [http://127.0.0.1:8001/markers/reset](http://127.0.0.1:8001/markers/reset)
curl -s -X POST [http://127.0.0.1:8002/reset](http://127.0.0.1:8002/reset)
curl -s [http://127.0.0.1:8001/markers](http://127.0.0.1:8001/markers)
curl -s [http://127.0.0.1:8001/poll](http://127.0.0.1:8001/poll)
```

3. In Unreal Editor 5.9, verify `ARatLandmarkTracker` has `bEnableAgentPolling` enabled and `CommandServerBaseUrl` set to `http://127.0.0.1:8001`, open **Window -> Output Log** filtered to `RAT TRACKER`, and start **Play (PIE)**.

4. Run a step test and inspect `/poll`:

```bat
cd /d C:\Users\zaukt\Projects\rodeos\src\rodeos_landmark_loop
python test_marker_step.py
curl -s [http://127.0.0.1:8001/poll](http://127.0.0.1:8001/poll)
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

## VectorWorld: A Computational World Engine for RodeOS

VectorWorld is a native computational engine within RodeOS. It provides a structured environment for representing entities, relationships, multidimensional states, and system dynamics as computational worlds.

Rather than treating a simulation as a fixed sequence of predefined operations, VectorWorld provides a world model in which entities and their relationships can be represented and manipulated through explicit computational rules.

### Core Concepts

- **Entities** - Represent objects or components within a computational world, with associated vector-based features and state.
- **Relations** - Define explicit connections between entities.
- **Vector Layer** - Provides vector-based representations and operations for entities and their relationships.
- **Lattice and Dynamics** - Introduces structured state spaces, transition rules, and computational gates.
- **Reversible Kernel** - Executes forward state transitions and supports reverse operations.
- **World Runtime** - Creates and manages individual computational worlds and coordinates their components.

### Integration with RodeOS

VectorWorld is exposed through the RodeOS backend as a native API capability. It is designed to work alongside RodeOS primitives, including Coordinators, Assays, Observations, Arguments, and Flows.

This provides an architectural foundation for RodeOS agents and workflows to create computational worlds, add entities and relations, execute state transitions, and record observations.

VectorWorld is an independent RodeOS capability and does not require any proprietary orchestration layer.

### Computational Architecture

VectorWorld currently brings together two complementary computational structures:

1. **Entity and Interaction Model** - A vector-based representation of entities and their relationships.
2. **Lattice and Reversible Dynamics** - A structured state-transition system with forward and reverse execution.

These structures are currently implemented as distinct components. Their deeper mathematical coupling remains an area for further development and validation.

### Current Implementation

The initial integration includes:

- VectorWorld engine modules.
- World runtime and session management.
- FastAPI endpoints for world creation, entity and relation management, and kernel execution.
- Integration with the existing RodeOS application.
- Unit tests covering engine components and runtime behavior.

The current implementation establishes the computational infrastructure. It is not yet a biologically validated simulation model and does not claim that arbitrary biological systems can already be reproduced or predicted.

### Long-Term Direction

VectorWorld is intended to become a general computational substrate for RodeOS, enabling agents to construct, explore, modify, and evaluate structured worlds as part of reproducible research and simulation workflows.
### Running Tests
Run `pytest` from `apps/rodeos-camembert-v1/backend`.

