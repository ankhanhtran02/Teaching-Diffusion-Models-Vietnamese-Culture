<#
Set up this repo on native Windows to run on an Intel Arc GPU (integrated or discrete)
through PyTorch's Intel GPU (XPU) backend. Run it from the repo folder on Windows:

    powershell -ExecutionPolicy Bypass -File scripts\setup_windows_xpu.ps1

It creates .venv, installs PyTorch's XPU build, installs the project with that torch
pinned (so pip can't swap it for a CPU-only wheel from PyPI), and checks that the GPU is
visible. Re-running it is safe. Needs Python 3.10-3.13 (winget install Python.Python.3.12)
and an up-to-date Intel graphics driver.
#>
param(
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not $Python) {
    $Python = @("Python312", "Python313", "Python311", "Python310") |
        ForEach-Object { Join-Path $env:LOCALAPPDATA "Programs\Python\$_\python.exe" } |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
    if (-not $Python) {
        throw "No Python 3.10-3.13 found. Install one with: winget install Python.Python.3.12"
    }
}
Write-Host "Using $Python"

if (-not (Test-Path .venv\Scripts\python.exe)) {
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "creating .venv failed" }
}
$py = (Resolve-Path .venv\Scripts\python.exe).Path

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "python $args failed with exit code $LASTEXITCODE" }
}

Invoke-Py -m pip install --upgrade pip
Write-Host "Installing PyTorch for Intel GPUs (large download)..."
Invoke-Py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu

# Pin the XPU build, as the Dockerfile pins NVIDIA's build.
$pins = foreach ($dist in "torch", "torchvision") {
    "$dist==" + (& $py -c "import importlib.metadata as m; print(m.version('$dist'))")
}
Set-Content -Path .venv\torch-pins.txt -Value $pins -Encoding ascii
Write-Host "Pinned: $($pins -join ', ')"

Write-Host "Installing the project..."
Invoke-Py -m pip install --constraint .venv\torch-pins.txt -e ".[dev]"

Invoke-Py -c @"
import torch
ok = torch.xpu.is_available()
print('torch', torch.__version__, '| XPU available:', ok)
if ok:
    print('GPU:', torch.xpu.get_device_name(0))
    x = torch.randn(256, 256, device='xpu', dtype=torch.float16)
    print('fp16 matmul on XPU: OK', tuple((x @ x).shape))
raise SystemExit(0 if ok else 1)
"@
Write-Host "Setup complete. Activate with: .venv\Scripts\Activate.ps1"
