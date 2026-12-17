# TSE_DZHYNSA_BOT

Some posts in Ukrainian Telegram news channels are paid placements published without the advertising mark ("джинса").
This project collects new posts from 14 public Ukrainian channels once a day with Telethon.
Posts the channels mark as ads become free training labels: the mark is removed and a model learns what an ad looks like.
Every post is then classified as `ad`, `regular` or `dzhynsa` (unmarked, but the model says it reads like an ad), with a TF-IDF baseline and, as a second opinion with a written reason, an LLM (Claude Haiku) that can search the channels' own posts.
The owner reviews the top-20 suspects weekly, and in Lab 5 a Telegram bot agent sends subscribers a digest of suspected hidden ads with the evidence.

Design document: [docs/design.md](docs/design.md).

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in |
|---|---|---|
| Repository reproducible from a clean clone | CI is green; `make setup` and `make lint` succeed on a fresh clone | Lab 1 |
| Design document exists and is current | `docs/design.md` follows the template, every section filled or marked as an assumption | Lab 1 |
| Data versioned | `make pull` (DVC, MinIO remote `s3://dvc`) retrieves `data/raw`; checksum below | Lab 2 |
| Pipeline idempotent | the same day run twice gives the same row counts, pasted below | Lab 2 |
| Quality gate present | `make bad-batch` fails `quality_check`; screenshots in `docs/screenshots/` | Lab 2 |
| Experiments tracked | every run in MLflow experiment `dzhynsa-lab2` has params, metrics, `data_version`, `git_commit` | Lab 2 |
| Model registered with lineage | `dzhynsa-tfidf@champion` tagged with `data_version` and `git_commit`; `make reproduce` rebuilds it | Lab 2 |
| LLM component evaluated | `eval/questions_v1.yaml` (44 questions): hit@k, MRR and LLM-judge answer score logged as runs in MLflow `dzhynsa-lab3-rag`; the LLM classifier is logged in `dzhynsa-lab2` next to TF-IDF on the same test sample | Lab 3 |
| Prompts versioned | prompt files in `prompts/`; `prompt_<role>_sha256` is a parameter of every LLM run | Lab 3 |
| Cost and latency recorded | every LLM run logs tokens in / out, `cost_usd`, p50 / p95 / cold latency | Lab 3 |
| Services containerized | `docker/ml.Dockerfile`, `docker/llm.Dockerfile` (and `docker/mlflow.Dockerfile`), built by `scripts/up.ps1` inside Minikube as `dzhynsa-ml:<git short sha>`, `dzhynsa-llm:<git short sha>`; `/health` reports `git_sha` | Lab 4 |
| Services deployed with health contracts | `kubectl -n dzhynsa get pods,svc` below, all 1/1; with the alias missing the pod stays 0/1, `/health` returns 503 and the Service has no endpoint for it (`docs/lab4/health_missing_model.txt`) | Lab 4 |
| Monitoring scheduled | CronJob `drift` every 5 min (Evidently → Pushgateway → Prometheus); Grafana dashboard with two windows (`docs/screenshots/lab4_grafana_drift.png`) | Lab 4 |
| Drift signal reaches a human | 30 % of a replayed window with a promo block: `n_links` drift 0.42 > 0.3, alert received in Telegram (`docs/screenshots/lab4_telegram_alert.png`, `docs/lab4/drift_run.txt`) | Lab 4 |
| One command brings the system up | `powershell -ExecutionPolicy Bypass -File scripts\up.ps1`: 24 min from an empty Minikube, ~1 min on a running one, ends with a smoke `/predict` (`docs/lab4/up_clean.txt`) | Lab 4 |

## Quick start

```bash
make setup   # install the pinned environment with uv
make lint    # run ruff
uv run pre-commit install   # run ruff automatically before every commit
```

## Lab 2: data pipeline, versioning, baseline, MLflow

```bash
cp .env.example .env   # local defaults work as is
make up                # PostgreSQL 16, MinIO (pgsty/silo), MLflow :5000, Airflow :8080
make pull              # DVC: raw posts from MinIO into data/raw
make run DAY=2026-09-10      # one Kyiv day through ingest_daily
make count DAY=2026-09-10    # rows for that day
make rerun DAY=2026-09-10    # same day again, then make count again
make bad-batch         # quality gate fails on purpose
make train             # rule vs TF-IDF + LR, logged and registered as champion
make reproduce         # rebuild champion from its commit and data version
```

Without `make` (e.g. Windows PowerShell), run the Python steps as `uv run --env-file .env python -m tse_dzhynsa_bot.train --register` and `uv run --env-file .env python -m tse_dzhynsa_bot.reproduce --alias champion`. `--env-file .env` is required: it sets `MLFLOW_TRACKING_URI` and the MinIO keys (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`); without it MLflow logs to a local sqlite file. The model is saved with `cloudpickle` (skops serialization hung).

**Data.** 14 public channels (`configs/channels.yaml`), posts 2026-06-01..2026-10-27, collected by `make backfill` with the owner's Telegram account. One file per channel and Kyiv day: `data/raw/<channel>/<YYYY-MM-DD>.jsonl.gz`. DVC remote: S3 (MinIO, `s3://dvc`, endpoint `http://localhost:9000`), config in `.dvc/config`, keys in `.env`. 113,761 posts (85,367 with text), 483 of them marked as ads; 2,086 files, 17.8 MB (no sampling needed below 200 MB). Checksum after `make pull`: `data/raw.dvc` md5 `7cb3535292c351068d6c6da584d5a45b.dir` (= `data_version` in MLflow).

**Batch.** `ingest_daily` uses `CronDataIntervalTimetable("@daily", timezone="Europe/Kyiv")`. The batch is the run's logical date (= data interval start) as a Kyiv day, never the current time, so manual runs and backfills pick the same day. The DAG reads files, not Telegram, so it runs without Telegram keys.

**Idempotency.** `load` and `build_features` delete the day, then insert, in one transaction (`warehouse.replace_day`).

| Run of 2026-09-10 | posts_clean | features |
|---|---|---|
| first | 760 | 760 |
| second (`make rerun`) | 760 | 760 |

**Quality gate.** `make bad-batch` feeds `tests/fixtures/bad_batch`: 6 channels whose 60 posts all lost their text (a broken export). `validate` passes (schema is fine), `quality_check` fails: `0 clean rows < 50; 0 channels < 5; empty-text share 1.00 > 0.7`. Thresholds in `configs/quality.yaml`. Screenshots: `docs/screenshots/failed.png`, `docs/screenshots/success.png`.

**Baseline vs model** (test 2026-10-01..27, label = the channel's own ad mark, cut from the text):

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Hand rule (`rule.py`) | 0.005 | 0.005 | 0.758 | 0.010 |
| TF-IDF + LR (`train.py`) | **0.749** | **0.644** | **0.684** | **0.663** |

**Reproduction.** `make reproduce` reads `git_commit` and `data_version` from `dzhynsa-tfidf@champion`, checks the commit out in `.repro/`, runs `dvc pull`, retrains and fails if test PR-AUC differs by more than **0.01** (covers thread and BLAS differences; the split and seeds are fixed).

**Result.** MLflow experiment `dzhynsa-lab2`, model `dzhynsa-tfidf` v1 `@champion` (run, `git_commit` and `data_version` are stored as tags of the registered version). `make reproduce`: `reproduced pr_auc 0.7494, registered 0.7494, diff 0.0000, tol 0.01` (pass).

## Lab 3: LLM baseline and retrieval

```bash
# .env needs ANTHROPIC_API_KEY (Claude Haiku); every other setting is in configs/rag.yaml
make index    # PowerShell: uv run --env-file .env python -m tse_dzhynsa_bot.rag build
uv run --env-file .env python -m tse_dzhynsa_bot.rag search "хто рекламував VPN" --k 5
uv run --env-file .env python -m tse_dzhynsa_bot.llm_classify --mode zero_shot   # or few_shot
uv run --env-file .env python -m tse_dzhynsa_bot.rag_eval --top-k 3 5 10        # --no-llm: retrieval only
uv run --env-file .env python -m tse_dzhynsa_bot.mine_dzhynsa --entities configs/dzhynsa_entities.yaml
uv run --env-file .env python -m tse_dzhynsa_bot.gold_eval --prompt prompts/classify_v3.md   # hand-labelled set
powershell -ExecutionPolicy Bypass -File scripts\run_lab3.ps1                  # the whole chain, logged to logs\
```

**Index.** `make index` prints the document count. November corpus (`configs/rag.yaml`): `index b58353bac297: 15070 documents, 16553 chunks`. Full corpus June to November (`configs/rag_full.yaml`): `index 71b41070a013: 101237 documents, 109216 chunks, embedded in 6999.7 s`. Chunks of 800 characters (100 overlap), `intfloat/multilingual-e5-small` on CPU, PostgreSQL 16 + pgvector (`pgvector/pgvector:pg16`). LLM: Claude Haiku 5.5 through the Anthropic API (provider, model and address in the config; Ollama works through the same client).

**LLM vs Lab 2 baseline** (same label and test month; fixed sample of 1,000 posts with all 95 marked ads; TF-IDF scored on the same rows):

| Model | Prompt | PR-AUC | Precision | Recall | F1 | p95, s | Cost, USD |
|---|---|---|---|---|---|---|---|
| LLM zero-shot | `classify_v1.md` | 0.831 | 0.294 | 0.958 | 0.450 | 2.77 | 0.13 |
| LLM zero-shot | `classify_v2.md` | 0.863 | 0.722 | **0.958** | **0.824** | 2.15 | 0.13 |
| LLM few-shot | `classify_v2.md` | 0.861 | 0.664 | **0.958** | 0.784 | 2.32 | 0.20 |
| TF-IDF + LR | none | **0.963** | **0.970** | 0.684 | 0.802 | - | 0 |

**Hand-labelled `dzhynsa` set** (447 unmarked posts labelled by the owner: 152 commercial, 56 political, 239 not paid; `python -m tse_dzhynsa_bot.gold_eval [--prompt prompts/classify_v3.md]`):

| Model | Recall commercial | Recall political | False flags | Precision | PR-AUC |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.37 | 0.04 | **0.03** | **0.88** | 0.81 |
| LLM, `classify_v2.md` | **0.97** | 0.12 | 0.14 | 0.82 | 0.88 |
| LLM, `classify_v3.md` | 0.96 | **0.36** | 0.14 | 0.83 | **0.92** |

**Retrieval and answers, `top_k` sweep** (44 questions, November index):

| `top_k` | Hit rate | MRR | Answer score (1-5, LLM judge) | Answer p95, s |
|---|---|---|---|---|
| 3 | 0.545 | 0.473 | 3.82 | 4.0 |
| 5 | 0.614 | 0.489 | 3.77 | 4.8 |
| 10 | 0.659 | 0.496 | 3.89 | 4.8 |

On the full corpus (101k posts) hit@10 drops to 0.545 and MRR to 0.332. Interpretation, latency and cost (local model vs API): `docs/design.md` 6.3, 6.7, 7.2.

## Lab 4: serving on Minikube, monitoring and drift

**One command** (Windows PowerShell, from the repository root):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\up.ps1
```

Needs Docker Desktop (≥ 6 GB for containers), [Minikube 1.33.1](https://github.com/kubernetes/minikube/releases/tag/v1.33.1), kubectl 1.30, uv, git and `.env` (copy `.env.example`; `ANTHROPIC_API_KEY` for the LLM service, `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for alerts: write to the bot once, then read the chat id from `https://api.telegram.org/bot<token>/getUpdates`). The script starts PostgreSQL + MinIO (Compose), starts Minikube (4 GB, 2 CPU, Kubernetes 1.30.0), builds the three images inside Minikube tagged with `git rev-parse --short HEAD`, creates Secrets and ConfigMaps from `.env` and repo files, applies `k8s/`, trains and registers `dzhynsa-tfidf@champion` in the in-cluster MLflow if it is not there (data from `dvc pull`), waits for every Deployment, sends a smoke request to `/predict` and prints `kubectl get pods,svc`. Measured: **24 min** from an empty Minikube (13 of them building images), **35-65 s** on a running cluster (`-SkipBuild`, `-SkipSeed` skip those steps). Breakdown: `docs/design.md` 7.3.

```text
health: {"status":"ok","model":"dzhynsa-tfidf/1","alias":"champion","threshold":0.39,"run_id":"508c18abc26540ea9bde5b5097b16a7c","git_sha":"b634add"}
predict: {"verdict":"dzhynsa","p_ad":0.438806,"marked":false,"threshold":0.39,"model":"dzhynsa-tfidf/1"}

NAME                                READY   STATUS      RESTARTS   AGE
pod/alertmanager-7f9697f647-5hbsq   1/1     Running     0          4m41s
pod/drift-29957630-4wksl            0/1     Completed   0          7m11s
pod/drift-29957635-j7wqf            0/1     Completed   0          2m12s
pod/grafana-645785b789-ws5s7        1/1     Running     0          18m
pod/llm-7b79df7fcb-vwf2t            1/1     Running     0          4m41s
pod/ml-56487cdd48-gs9tq             1/1     Running     0          10m
pod/mlflow-5549877644-cb7jn         1/1     Running     0          9m9s
pod/prometheus-6d59746bbc-fwxmm     1/1     Running     0          4m41s
pod/pushgateway-55d46dbbbf-zjbmg    1/1     Running     0          18m

NAME                   TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)    AGE
service/alertmanager   ClusterIP   10.99.91.222     <none>        9093/TCP   18m
service/grafana        ClusterIP   10.97.131.189    <none>        3000/TCP   18m
service/llm            ClusterIP   10.104.89.26     <none>        8001/TCP   18m
service/ml             ClusterIP   10.104.120.195   <none>        8000/TCP   18m
service/mlflow         ClusterIP   10.109.9.162     <none>        5000/TCP   18m
service/prometheus     ClusterIP   10.103.102.75    <none>        9090/TCP   18m
service/pushgateway    ClusterIP   10.102.118.183   <none>        9091/TCP   18m
```

**What runs** (`k8s/`, topology in `docs/design.md` 6.1): `ml` (TF-IDF champion behind `/predict`, `/health`, `/livez`, `/metrics`), `llm` (thin client of the Claude API, `/ask`, `/classify`; model, prompts and top-k from `configs/rag.yaml` and `prompts/` mounted as ConfigMaps), `mlflow` (tracking server and registry, sqlite on a PVC, reached as `http://mlflow:5000`), CronJob `drift`, Pushgateway, Prometheus, Alertmanager, Grafana. Each service: Deployment + Service, ConfigMap, Secret, readiness probe on `/health`, liveness on `/livez`. Images by hand: `& minikube docker-env --shell powershell | Invoke-Expression; docker build -t dzhynsa-ml:$(git rev-parse --short HEAD) -f docker/ml.Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) .` (same for `llm`).

**Readiness is honest.** `/health` returns 503 until `models:/dzhynsa-tfidf@champion` is loaded; liveness only checks the process, so a missing model keeps the pod out of the Service instead of restart-looping it. Test with an alias that does not exist (`kubectl -n dzhynsa set env deploy/ml MODEL_ALIAS=missing`): the new pod stays 0/1, its `/health` says `503 {"status":"not_ready","model":"dzhynsa-tfidf@missing","error":"... alias missing not found."}`, the old pod keeps serving (`docs/lab4/health_missing_model.txt`).

**The alias is the deployment** (`docs/lab4/alias_switch.txt`): with the same image `dzhynsa-ml:b634add`, `/health` showed `dzhynsa-tfidf/1`; `train.py --register` registered v2 as `@champion`; `kubectl -n dzhynsa rollout restart deployment/ml`; `/health` and `/predict` now report `dzhynsa-tfidf/2`. To move the alias by hand: `uv run python scripts/promote.py --version 1` (with `MLFLOW_TRACKING_URI` on a port-forward to `svc/mlflow`).

**Drift: inject, detect, alert.**

```powershell
kubectl -n dzhynsa port-forward svc/ml 8081:8000      # another terminal (Airflow has :8080)
uv run python scripts/replay.py --n 300                                 # clean held-out October posts
uv run python scripts/replay.py --n 300 --shift-frac 0.3 --seed 1      # 30 % get a hidden-promo block
kubectl -n dzhynsa port-forward svc/grafana 3000:3000                   # http://localhost:3000
```

The shift is documented in `scripts/replay.py`: on 30 % of the rows (90 of 300) a promo block is appended to the text (discount with a promo code, a shop link and a `t.me` invite link), so `n_links` grows by 2 and `has_promo_code`, `has_invite_link` turn on. Every row goes through `POST /predict`; the service logs it, and that log is the current window. The CronJob compares the last 15 minutes with the champion's reference sample every 5 minutes:

| Window | rows | `n_links` (Wasserstein, normed) | `has_promo_code` | P(ad) | share of drifted columns |
|---|---|---|---|---|---|
| clean batch only | 302 | 0.09 | 0.02 | 0.05 | 0.22 |
| clean + shifted | 602 | 0.21 | 0.23 | 0.08 | 0.33 |
| shifted batch only | 300 | **0.42** | 0.34 | 0.15 | 0.44 |

The alert fires on `n_links` > 0.3, not on the share of drifted columns (it stayed below Evidently's 0.5). Why 0.3, what false alarms and misses cost, and who the consumer is: `docs/design.md` 6.6. Alertmanager sent it to the owner's Telegram:

![Drift alert in Telegram](docs/screenshots/lab4_telegram_alert.png)

![Grafana: two windows of drift and service metrics](docs/screenshots/lab4_grafana_drift.png)

Other alerts in `k8s/monitoring/alerts.yml`: prediction drift (P(ad) > 0.5), a stale window (newest logged request older than 26 h, one daily batch missed; an empty log alerts too), a drift job that stopped pushing, and a service that is down for 10 min. Serving latency, memory and cost: `docs/design.md` 6.3, 6.7, 7.3. The stretch goal (an alert that starts retraining) is not built: promotion stays the owner's decision (5.5).

**Real traffic every day (Lab 2 + Lab 4 as one system).** The Airflow DAG `ingest_daily` (Lab 2) collects yesterday's posts from Telegram, validates them, builds features and passes the quality gate; its task `serve` then sends every post of the day to the ML service in the cluster (`POST /predict` on NodePort 30800; Airflow joins the `minikube` Docker network through `docker-compose.lab4.yml`). The service logs each request, so the drift job tests the real day, not only the replay. The laptop cannot keep Airflow and Minikube up together, so Minikube stays up and Airflow runs only for the batch:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\ingest.ps1                    # yesterday (Kyiv): Airflow up, DAG, Airflow down
powershell -ExecutionPolicy Bypass -File scripts\ingest.ps1 -Day 2026-12-16    # a given day
powershell -ExecutionPolicy Bypass -File scripts\schedule_ingest.ps1           # daily Windows task at 09:00
```

Each run is logged to `logs\ingest_<time>.log`. The freshness alert waits 26 h, one daily batch plus slack. First real days (`docs/lab4/real_day.txt`): 2026-12-16, 744 posts collected, 530 after cleaning sent to `/predict`; 2026-12-15, a window of 478 real posts scored `n_links` 0.07 (no alert) while `hour_of_day` scored 0.51, because one day's posting hours differ from the training months': one reason the alert is on `n_links`, not on the share of drifted columns.
