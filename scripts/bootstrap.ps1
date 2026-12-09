$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$falcoPython = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (!(Test-Path -LiteralPath $falcoPython)) { throw "Create Python 3.11 .venv first" }
& python -m uv pip install --python $falcoPython torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "PyTorch download/install failed" }
& python -m uv pip install --python $falcoPython -r requirements-local.txt --index-url https://pypi.org/simple
if ($LASTEXITCODE -ne 0) { throw "Dependencies failed" }
& $falcoPython scripts/check_portable_ops.py
if ($LASTEXITCODE -ne 0) { throw "Operator validation failed" }
& $falcoPython scripts/download_weights.py
& $falcoPython scripts/preflight.py
if ($LASTEXITCODE -ne 0) { throw "Assets incomplete: see outputs/preflight.json" }
& $falcoPython -u scripts/run_smoke.py
if ($LASTEXITCODE -ne 0) { throw "Smoke test failed" }
& $falcoPython -m pip freeze > outputs/environment-freeze.txt
