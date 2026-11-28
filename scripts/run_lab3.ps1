# Runs the whole Lab 3 chain unattended and logs every step to logs\lab3_<time>.log.
# Before starting: docker compose up -d, ANTHROPIC_API_KEY in .env (LLM = Claude Haiku, configs/rag.yaml).
#   powershell -ExecutionPolicy Bypass -File scripts\run_lab3.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path logs | Out-Null
$log = "logs\lab3_$(Get-Date -Format yyyyMMdd_HHmm).log"

function Step($name, [string[]]$cmd) {
    $t = Get-Date
    "`n===== $name  ($t) =====" | Tee-Object -FilePath $log -Append | Out-Host
    & uv run --env-file .env python -m @cmd 2>&1 | Tee-Object -FilePath $log -Append | Out-Host
    $ok = $LASTEXITCODE -eq 0
    "----- ${name}: $(if ($ok) {'OK'} else {"FAILED ($LASTEXITCODE)"}), $([int]((Get-Date) - $t).TotalMinutes) min" |
        Tee-Object -FilePath $log -Append | Out-Host
    return $ok
}

# keep the laptop awake while plugged in (restored at the end)
powercfg /change standby-timeout-ac 0

# the November index is already built (make index); LLM runs first, the long full index last
Step "rag eval retrieval" @("tse_dzhynsa_bot.rag_eval", "--top-k", "3", "5", "10", "--no-llm") | Out-Null
Step "llm zero-shot" @("tse_dzhynsa_bot.llm_classify", "--mode", "zero_shot") | Out-Null
Step "rag eval answers" @("tse_dzhynsa_bot.rag_eval", "--top-k", "3", "5", "10") | Out-Null
Step "llm few-shot" @("tse_dzhynsa_bot.llm_classify", "--mode", "few_shot") | Out-Null
if (Step "full index" @("tse_dzhynsa_bot.rag", "build", "--config", "configs/rag_full.yaml")) {
    Step "rag eval retrieval, full corpus" @("tse_dzhynsa_bot.rag_eval", "--config", "configs/rag_full.yaml", "--top-k", "3", "5", "10", "--no-llm") | Out-Null
}

powercfg /change standby-timeout-ac 30
"`n===== done $(Get-Date) =====" | Tee-Object -FilePath $log -Append
