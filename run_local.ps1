param([int]$Pool=16,[int]$Steps=50,[double]$Margin=0)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$falcoPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (!(Test-Path -LiteralPath $falcoPython)) { throw "Missing .venv; see DELIVERY.md" }
& $falcoPython scripts/preflight.py
if ($LASTEXITCODE -ne 0) { throw "Preflight incomplete. See outputs/preflight.json" }
& $falcoPython -u scripts/run_smoke.py --pool $Pool --steps $Steps --margin $Margin
if ($LASTEXITCODE -ne 0) { throw "FALCO run failed; inspect console/logs" }
