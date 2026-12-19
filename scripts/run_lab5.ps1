# Lab 5: the agent's evaluation set, twice, against the Lab 4 services on Minikube.
#   powershell -ExecutionPolicy Bypass -File scripts\run_lab5.ps1            # runs lc4-r1 and lc4-r2
#   powershell -ExecutionPolicy Bypass -File scripts\run_lab5.ps1 -Labels r3 -Effort medium
# Needs the cluster up (scripts\up.ps1), the warehouse (docker compose postgres) and
# ANTHROPIC_API_KEY in .env. Port-forwards: ml 8081 -> 8000, llm 8001 -> 8001 (configs/agent.yaml).
param([string[]]$Labels = @("lc4-r1", "lc4-r2"), [string]$Effort = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"

$pf = @()
foreach ($p in @(@("ml", "8081:8000", 8081), @("llm", "8001:8001", 8001))) {
    if (-not (Test-NetConnection localhost -Port $p[2] -InformationLevel Quiet -WarningAction SilentlyContinue)) {
        $pf += Start-Process kubectl -ArgumentList "-n dzhynsa port-forward svc/$($p[0]) $($p[1])" -PassThru -WindowStyle Hidden
    }
}
Start-Sleep 4
try {
    foreach ($u in "http://localhost:8081/health", "http://localhost:8001/health") {
        Write-Host "$u -> $((Invoke-WebRequest -UseBasicParsing $u).Content)"
    }
    foreach ($l in $Labels) {
        $extra = if ($Effort) { @("--effort", $Effort) } else { @() }
        uv run --env-file .env python -m tse_dzhynsa_bot.agent_eval --label $l @extra
        if ($LASTEXITCODE -ne 0) { throw "eval $l failed" }
    }
    uv run python -m tse_dzhynsa_bot.agent_eval --compare @Labels
} finally {
    $pf | ForEach-Object { Stop-Process -Id $_.Id -ErrorAction SilentlyContinue }
}
