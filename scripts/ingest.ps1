# Daily ingest on a laptop: Minikube stays up, Airflow is started only for the run.
#   powershell -ExecutionPolicy Bypass -File scripts\ingest.ps1                  # yesterday (Kyiv)
#   powershell -ExecutionPolicy Bypass -File scripts\ingest.ps1 -Day 2026-12-15  # a given day
# Starts the Lab 2 stack (PostgreSQL, MinIO, MLflow, scoring API, Airflow) joined to the
# minikube Docker network, runs DAG ingest_daily for the day (collect from Telegram ->
# validate -> features -> quality gate -> predictions table + every post to the ML
# service in the cluster, whose request log is the drift job's window), then stops
# Airflow, the API and the Lab 2 MLflow again to give the RAM back (-KeepUp leaves them).
# Lab 5: after a successful run the agent drafts the day's dzhynsa digest and @dzhynsa_bot
# sends the draft to the owner with an approve button (-NoDigest skips it; tg_bot.py).
# scripts\schedule_ingest.ps1 registers this script as a daily Windows task.
param([string]$Day = "", [switch]$KeepUp, [int]$TimeoutMin = 40, [switch]$NoDigest)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$log = Join-Path $root "logs\ingest_$(Get-Date -Format yyyyMMdd_HHmmss).log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
Start-Transcript -Path $log | Out-Null
$compose = @("compose", "-f", "docker-compose.yml", "-f", "docker-compose.lab4.yml")
$af = "tse_dzhynsa_bot-airflow-1"
function Say($m) { Write-Host "`n== $(Get-Date -Format HH:mm:ss) $m" -ForegroundColor Cyan }
function Native { # run a native command, keep its output, ignore stderr noise (PS 5.1)
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $out = & $args[0] $args[1..($args.Count - 1)] 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE; $ErrorActionPreference = $old
    return [pscustomobject]@{ Code = $code; Out = $out }
}

try {
    if (-not $Day) {
        $kyiv = [TimeZoneInfo]::ConvertTimeBySystemTimeZoneId((Get-Date).ToUniversalTime(), "FLE Standard Time")
        $Day = $kyiv.Date.AddDays(-1).ToString("yyyy-MM-dd")
    }
    Say "ingest for $Day"

    if ((Native minikube status).Code -ne 0) {
        Say "minikube is down: starting it (scripts\up.ps1 brings up the rest)"
        & minikube start | Out-Host
    }
    $ready = (Native kubectl -n dzhynsa get deploy ml -o "jsonpath={.status.readyReplicas}").Out
    if ("$ready" -ne "1") { throw "ML service not ready in Minikube: run scripts\up.ps1 first" }

    Say "Lab 2 stack + Airflow (joined to the minikube network)"
    $r = Native docker @compose up -d postgres minio buckets mlflow api airflow
    if ($r.Code -ne 0) { $r.Out; throw "docker compose up failed" }

    Say "waiting for Airflow"
    $deadline = (Get-Date).AddMinutes(5)
    do {
        Start-Sleep 10
        $ok = (Native docker exec $af airflow dags list-import-errors).Code -eq 0
    } until ($ok -or (Get-Date) -gt $deadline)
    if (-not $ok) { throw "Airflow did not come up in 5 min" }
    Native docker exec $af airflow dags unpause ingest_daily | Out-Null

    $runId = "ingest__$Day"
    $existing = (Native docker exec $af airflow dags list-runs ingest_daily -o json).Out -join "`n"
    if ($existing -notmatch [regex]::Escape($runId)) {
        Say "trigger run $runId (logical date $Day 00:00 Kyiv)"
        $r = Native docker exec $af airflow dags trigger ingest_daily --run-id $runId --logical-date "${Day}T00:00:00+02:00"
        $r.Out | Select-Object -Last 3
        if ($r.Code -ne 0) { throw "trigger failed" }
    } elseif ($existing -match "$([regex]::Escape($runId))[^}]*`"state`":\s*`"failed`"") {
        Say "run $runId failed before: clearing its failed tasks to rerun them"
        $r = Native docker exec $af airflow tasks clear ingest_daily --start-date "${Day}T00:00:00+02:00" --end-date "${Day}T00:00:00+02:00" --only-failed --yes
        $r.Out | Select-Object -Last 3
    } else { Say "run $runId already exists: waiting for it" }

    $deadline = (Get-Date).AddMinutes($TimeoutMin)
    do {
        Start-Sleep 20
        $runs = ((Native docker exec $af airflow dags list-runs ingest_daily -o json).Out -join "`n") | ConvertFrom-Json
        $run = $runs | Where-Object run_id -eq $runId | Select-Object -First 1
        Write-Host "  $(Get-Date -Format HH:mm:ss) $runId : $($run.state)"
    } until ($run.state -in "success", "failed" -or (Get-Date) -gt $deadline)

    Say "task states"
    (Native docker exec $af airflow tasks states-for-dag-run ingest_daily $runId).Out | Out-Host
    if ($run.state -ne "success") { throw "run $runId ended as '$($run.state)'" }
    Say "done: the day's posts are in the warehouse and in the ML service's request log"

    if (-not $NoDigest) {
        Say "Lab 5: the agent drafts the digest, the bot sends it to the owner for approval"
        $pf = @()
        foreach ($p in @(@("ml", "8081:8000", 8081), @("llm", "8001:8001", 8001))) {
            if (-not (Test-NetConnection localhost -Port $p[2] -InformationLevel Quiet -WarningAction SilentlyContinue)) {
                $pf += Start-Process kubectl -ArgumentList "-n dzhynsa port-forward svc/$($p[0]) $($p[1])" -PassThru -WindowStyle Hidden
            }
        }
        Start-Sleep 4
        $env:PYTHONIOENCODING = "utf-8"
        $r = Native uv run --env-file .env python -m tse_dzhynsa_bot.tg_bot digest
        $r.Out | Select-Object -Last 3 | Out-Host
        $pf | ForEach-Object { Stop-Process -Id $_.Id -ErrorAction SilentlyContinue }
        if ($r.Code -ne 0) { Write-Warning "digest failed (the ingest itself succeeded)" }
    }
} finally {
    if (-not $KeepUp) {
        Say "stopping Airflow, scoring API and the Lab 2 MLflow (Minikube and the warehouse stay up)"
        Native docker @compose stop airflow api mlflow | Out-Null
    }
    Stop-Transcript | Out-Null
}
