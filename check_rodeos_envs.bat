@echo off
setlocal EnableDelayedExpansion

set "WSL_DISTRO=Ubuntu-24.04"
set "CONDA_EXE=C:\Users\zaukt\anaconda3\Scripts\conda.exe"
set "SLEAP_ENV_DIR=C:\Users\zaukt\anaconda3\envs\sleap"
set "NVCC_EXE=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
set "REPO_DIR=C:\Users\zaukt\Projects\rodeos"
set "ATTEMPT=0"

:loop
set /a ATTEMPT+=1
set "PASS=0"
set "WARN=0"
set "FAIL=0"

echo.
echo ============================================================
echo RodeOS Full Health Check (.bat) - Attempt #%ATTEMPT%
echo ============================================================

if not exist "%CONDA_EXE%" (
    echo [FAIL] conda.exe not found at %CONDA_EXE%
    set /a FAIL+=1
) else (
    echo [PASS] Conda found: %CONDA_EXE%
    set /a PASS+=1
)

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [FAIL] nvidia-smi not found in PATH.
    set /a FAIL+=1
) else (
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    if errorlevel 1 (
        echo [FAIL] nvidia-smi query failed.
        set /a FAIL+=1
    ) else (
        echo [PASS] NVIDIA driver and GPU visible.
        set /a PASS+=1
    )
)

where nvcc >nul 2>&1
if errorlevel 1 (
    if exist "%NVCC_EXE%" (
        echo [PASS] CUDA nvcc found at %NVCC_EXE%
        set /a PASS+=1
    ) else (
        echo [WARN] nvcc not found.
        set /a WARN+=1
    )
) else (
    echo [PASS] CUDA nvcc found in PATH.
    set /a PASS+=1
)

if exist "%CONDA_EXE%" (
    "%CONDA_EXE%" run -n rodeos-analysis python -c "import sys, torch, deeplabcut, fastapi, uvicorn, pydantic, numpy, PIL; assert sys.version.startswith('3.10.22'); assert torch.__version__.startswith('2.5.1'); assert deeplabcut.__version__ == '3.0.2'; assert torch.cuda.is_available(); print('rodeos-analysis OK:', sys.version.split()[0], torch.__version__, deeplabcut.__version__)"
    if errorlevel 1 (
        echo [FAIL] rodeos-analysis check failed.
        set /a FAIL+=1
    ) else (
        echo [PASS] rodeos-analysis intact.
        set /a PASS+=1
    )

    "%CONDA_EXE%" run -n rodeos python -c "import sys, pygad; print('rodeos OK:', sys.version.split()[0], pygad.__version__)"
    if errorlevel 1 (
        echo [WARN] rodeos check failed.
        set /a WARN+=1
    ) else (
        echo [PASS] rodeos intact.
        set /a PASS+=1
    )

    if exist "%SLEAP_ENV_DIR%" (
        "%CONDA_EXE%" run -n sleap python -c "import sys, numpy, PySide6, sleap; assert numpy.__version__ == '1.26.4'; assert PySide6.__version__ == '6.6.1'; assert sleap.__version__ == '1.6.6'; print('sleap OK:', sys.version.split()[0], sleap.__version__)"
        if errorlevel 1 (
            echo [WARN] sleap package check failed.
            set /a WARN+=1
        ) else (
            if exist "%SLEAP_ENV_DIR%\etc\conda\activate.d\set_pyside.bat" if exist "%SLEAP_ENV_DIR%\etc\conda\deactivate.d\unset_pyside.bat" (
                echo [PASS] sleap packages and hooks intact.
                set /a PASS+=1
            ) else (
                echo [WARN] sleap hooks missing.
                set /a WARN+=1
            )
        )
    ) else (
        echo [WARN] sleap environment not found.
        set /a WARN+=1
    )
)

where wsl >nul 2>&1
if errorlevel 1 (
    echo [WARN] WSL not available.
    set /a WARN+=1
) else (
    wsl -d %WSL_DISTRO% -e true >nul 2>&1
    if errorlevel 1 (
        echo [WARN] WSL distro %WSL_DISTRO% not reachable.
        set /a WARN+=1
    ) else (
        wsl -d %WSL_DISTRO% -e bash -lc "for p in $HOME/miniforge3/etc/profile.d/conda.sh $HOME/miniconda3/etc/profile.d/conda.sh $HOME/anaconda3/etc/profile.d/conda.sh; do [ -f \"$p\" ] && . \"$p\" && break; done; conda activate amber 2>/dev/null || exit 2; python -c 'import sys, numpy, cv2, tensorflow as tf, tf_keras, deeplabcut; print(\"amber OK:\", sys.version.split()[0], tf.__version__, deeplabcut.__version__)'"
        set "WSL_RC=!errorlevel!"
        if "!WSL_RC!"=="2" (
            echo [WARN] WSL2 %WSL_DISTRO% amber environment not found.
            set /a WARN+=1
        ) else if not "!WSL_RC!"=="0" (
            echo [WARN] WSL2 %WSL_DISTRO% amber check had an issue.
            set /a WARN+=1
        ) else (
            echo [PASS] WSL2 %WSL_DISTRO% amber environment intact.
            set /a PASS+=1
        )
    )
)

git -C "%REPO_DIR%" status -s -b >nul 2>&1
if errorlevel 1 (
    echo [FAIL] Git repository check failed.
    set /a FAIL+=1
) else (
    echo [PASS] Git repository reachable.
    set /a PASS+=1
)

echo ============================================================
echo Summary: %PASS