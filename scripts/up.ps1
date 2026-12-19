# Lab 4: one command from a clean clone to a running, monitored system on Minikube.
#   powershell -ExecutionPolicy Bypass -File scripts\up.ps1
# Needs: Docker Desktop (>= 6 GB for containers), minikube 1.33.1, kubectl, uv, and .env
# (copy .env.example; ANTHROPIC_API_KEY for the LLM service, TELEGRAM_* for alerts).
# Steps: compose (warehouse + MinIO) -> minikube -> 3 images tagged with the commit ->
# secrets/configmaps from repo files -> manifests -> champion in the in-cluster registry
# (trained once if missing) -> wait for readiness -> smoke request -> kubectl get.
# Real traffic: scripts\ingest.ps1 starts Airflow only for the daily DAG run, which sends
# every new post to the ML service (scripts\schedule_ingest.ps1 makes it a daily task).
param([switch]$SkipBuild, [switch]$SkipSeed)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$t0 = Get-Date
$ns = "dzhynsa"
function Say($m) { Write-Host "`n== $m  ($([int]((Get-Date) - $t0).TotalSeconds) s)" -ForegroundColor Cyan }
function Need($cmd) { if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd not found in PATH" } }
function Run { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }
function Quiet { # exit code of a native command whose output we drop (PS 5.1 turns stderr into errors)
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $args[0] $args[1..($args.Count - 1)] 2>&1 | Out-Null
    $code = $LASTEXITCODE; $ErrorActionPreference = $old; return $code
}
function PortForward($svc, $local, $remote) {
    $p = Start-Process kubectl -ArgumentList "-n $ns port-forward svc/$svc ${local}:$remote" -PassThru -WindowStyle Hidden
    Start-Sleep 4
    return $p
}

foreach ($c in "docker", "minikube", "kubectl", "uv", "git") { Need $c }
if (-not (Test-Path .env)) { throw ".env missing: copy .env.example to .env and fill it in" }
$envs = @{}
Get-Content .env | Where-Object { $_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$' } |
    ForEach-Object { $envs[$Matches[1]] = $Matches[2].Trim('"') }
function EnvOr($k, $d) { if ($envs[$k]) { $envs[$k] } else { $d } }

Say "warehouse (pgvector) and MinIO (DVC remote) from docker-compose"
Run docker compose up -d postgres minio buckets

Say "minikube"
if ((Quiet minikube status) -ne 0) {
    Run minikube start --driver=docker --memory=4096 --cpus=2 --kubernetes-version=v1.30.0
}

$tag = (git rev-parse --short HEAD).Trim()
if (git status --porcelain -- src configs prompts docker k8s) { Write-Warning "uncommitted changes: images are tagged $tag but contain them" }
if (-not $SkipBuild) {
    Say "images tagged with the commit ($tag), built by minikube's Docker daemon"
    & minikube docker-env --shell powershell | Invoke-Expression
    try {
        foreach ($n in "ml", "llm", "mlflow") {
            Run docker build -t "dzhynsa-${n}:$tag" -f "docker/$n.Dockerfile" --build-arg "GIT_SHA=$tag" .
        }
    } finally { # `docker-env --unset` also removes SSH_AUTH_SOCK, which throws when it is not set
        foreach ($v in "DOCKER_TLS_VERIFY", "DOCKER_HOST", "DOCKER_CERT_PATH", "MINIKUBE_ACTIVE_DOCKERD") {
            Remove-Item "Env:\$v" -ErrorAction SilentlyContinue
        }
    }
} else { # -SkipBuild after a new commit: the HEAD tag was never built, use the newest built one
    $built = @((minikube ssh "docker images dzhynsa-ml --format '{{.Tag}}'") -split "`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if ($built.Count -gt 0 -and $built -notcontains $tag) {
        Write-Warning "-SkipBuild: no images tagged $tag, using the newest built tag $($built[0])"
        $tag = $built[0]
    }
}

Say "namespace, secrets and configmaps (from .env and repo files)"
Run kubectl apply -f k8s/00-namespace.yaml
$pgUser = EnvOr "POSTGRES_USER" "dzhynsa"; $pgPass = EnvOr "POSTGRES_PASSWORD" "dzhynsa"
$warehouse = "postgresql+psycopg2://${pgUser}:${pgPass}@host.minikube.internal:5432/warehouse"
kubectl -n $ns create secret generic dzhynsa-secrets `
    --from-literal=ANTHROPIC_API_KEY="$(EnvOr 'ANTHROPIC_API_KEY' '')" `
    --from-literal=WAREHOUSE_URL="$warehouse" --dry-run=client -o yaml | kubectl apply -f -
$am = Join-Path $env:TEMP "alertmanager.yml"
if ($envs["TELEGRAM_BOT_TOKEN"] -and $envs["TELEGRAM_CHAT_ID"]) {
    $tpl = Get-Content k8s/monitoring/alertmanager.yml.tpl -Raw -Encoding UTF8  # PS 5.1 reads ANSI otherwise: broken emoji
    $tpl = $tpl.Replace("__TELEGRAM_BOT_TOKEN__", $envs["TELEGRAM_BOT_TOKEN"]).Replace("__TELEGRAM_CHAT_ID__", $envs["TELEGRAM_CHAT_ID"])
    [IO.File]::WriteAllText($am, $tpl)  # UTF-8 without BOM
} else {
    Write-Warning "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not in .env: alerts stay in Alertmanager only"
    [IO.File]::WriteAllText($am, "route: {receiver: none}`nreceivers: [{name: none}]`n")
}
kubectl -n $ns create secret generic alertmanager-config --from-file=alertmanager.yml=$am --dry-run=client -o yaml | kubectl apply -f -
$hash = @{ alertmanager = (Get-FileHash $am).Hash }  # config hashes: restart a pod only when its config changed
Remove-Item $am
$hash.prometheus = (Get-FileHash k8s/monitoring/prometheus.yml, k8s/monitoring/alerts.yml | ForEach-Object Hash) -join ""
$hash.llm = (Get-FileHash (@("configs/rag.yaml") + (Get-ChildItem prompts -File).FullName) | ForEach-Object Hash) -join ""
kubectl -n $ns create configmap llm-config --from-file=rag.yaml=configs/rag.yaml --dry-run=client -o yaml | kubectl apply -f -
kubectl -n $ns create configmap llm-prompts --from-file=prompts/ --dry-run=client -o yaml | kubectl apply -f -
kubectl -n $ns create configmap prometheus-config --from-file=k8s/monitoring/prometheus.yml --from-file=k8s/monitoring/alerts.yml --dry-run=client -o yaml | kubectl apply -f -
kubectl -n $ns create configmap grafana-dashboards --from-file=dzhynsa.json=k8s/monitoring/dashboard.json --dry-run=client -o yaml | kubectl apply -f -

Say "manifests (image tag $tag)"
Get-ChildItem k8s/*.yaml | Where-Object Name -ne "00-namespace.yaml" | ForEach-Object {
    (Get-Content $_.FullName -Raw).Replace("IMAGE_TAG", $tag) | kubectl apply -f -
    if ($LASTEXITCODE -ne 0) { throw "kubectl apply $($_.Name) failed" }
}
# config changes do not restart pods by themselves: the hash on the pod template does, and only
# when it changed (a blanket restart re-sends every firing alert from a fresh Alertmanager)
foreach ($d in $hash.Keys) {
    $h = (Get-FileHash -InputStream ([IO.MemoryStream]::new([Text.Encoding]::UTF8.GetBytes($hash[$d])))).Hash.Substring(0, 16)
    $patch = "{""spec"":{""template"":{""metadata"":{""annotations"":{""dzhynsa/config-hash"":""$h""}}}}}"
    kubectl -n $ns patch deployment $d --type merge -p $patch.Replace('"', '\"') | Out-Null
}
Run kubectl -n $ns rollout status deployment/mlflow --timeout=300s

if (-not $SkipSeed) {
    Say "champion in the in-cluster registry"
    $pf = PortForward "mlflow" 5001 5000
    try {
        $env:MLFLOW_TRACKING_URI = "http://localhost:5001"
        $has = Quiet uv run python -c "from mlflow import MlflowClient; MlflowClient().get_model_version_by_alias('dzhynsa-tfidf', 'champion')"
        if ($has -ne 0) {
            Write-Host "no dzhynsa-tfidf@champion yet: training it once (data from DVC)"
            $env:AWS_ACCESS_KEY_ID = EnvOr "AWS_ACCESS_KEY_ID" "minio"
            $env:AWS_SECRET_ACCESS_KEY = EnvOr "AWS_SECRET_ACCESS_KEY" "minio12345"
            if (-not (Test-Path data/raw)) { Run uv run dvc pull }
            Run uv run python -m tse_dzhynsa_bot.train --register
            # the ML pod has been retrying since the start; a fresh pod loads the new champion at once
            Run kubectl -n $ns rollout restart deployment/ml
        } else { Write-Host "champion already registered" }
    } finally {
        Stop-Process -Id $pf.Id -ErrorAction SilentlyContinue
        Remove-Item Env:MLFLOW_TRACKING_URI -ErrorAction SilentlyContinue
    }
}

Say "waiting for readiness"
foreach ($d in "ml", "pushgateway", "prometheus", "alertmanager", "grafana") {
    Run kubectl -n $ns rollout status "deployment/$d" --timeout=300s
}
kubectl -n $ns rollout status deployment/llm --timeout=180s
if ($LASTEXITCODE -ne 0) { Write-Warning "llm not ready (ANTHROPIC_API_KEY? kubectl -n $ns logs deploy/llm)" }

Say "smoke request"
$pf = PortForward "ml" 18000 8000
try {
    $health = Invoke-RestMethod http://localhost:18000/health
    $body = @{ text = "Тільки сьогодні знижка 30% за промокодом KYIV30 https://shop.example.ua"; channel = "smoke"; id = 1 } | ConvertTo-Json
    $pred = Invoke-RestMethod -Method Post -Uri http://localhost:18000/predict -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
    Write-Host "health: $($health | ConvertTo-Json -Compress)"
    Write-Host "predict: $($pred | ConvertTo-Json -Compress)"
} finally { Stop-Process -Id $pf.Id -ErrorAction SilentlyContinue }

kubectl -n $ns get pods,svc
Say "done in $([int]((Get-Date) - $t0).TotalMinutes) min"
Write-Host @"
Daily real traffic: powershell -ExecutionPolicy Bypass -File scripts\ingest.ps1   (Airflow up, DAG, Airflow down)
UIs (each in its own terminal):
  kubectl -n $ns port-forward svc/grafana 3000:3000       http://localhost:3000
  kubectl -n $ns port-forward svc/prometheus 9090:9090    http://localhost:9090/alerts
  kubectl -n $ns port-forward svc/mlflow 5001:5000        http://localhost:5001
  kubectl -n $ns port-forward svc/ml 8081:8000            uv run python scripts/replay.py   (Airflow has :8080)
  kubectl -n $ns port-forward svc/llm 8001:8001           http://localhost:8001/docs
"@
