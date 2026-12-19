# TSE_DZHYNSA_BOT

Some posts in Ukrainian Telegram news channels are paid placements published without the advertising mark ("джинса").
This project collects new posts from 14 public Ukrainian channels once a day with Telethon.
Posts the channels mark as ads become free training labels: the mark is removed and a model learns what an ad looks like.
Every post is then classified as `ad`, `regular` or `dzhynsa` (unmarked, but the model says it reads like an ad), with a TF-IDF baseline and, as a second opinion with a written reason, an LLM (Claude Haiku) that can search the channels' own posts.
The owner reviews the top-20 suspects weekly, and in Lab 5 an agent answers questions about the posts, checks posts with the model and drafts a digest of suspected hidden ads; sending it stays the owner's decision.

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
| Agent traced and evaluated | `eval/agent_tasks_v1.yaml` (19 tasks: a daily digest, LLM escalation and no-escalation, owner feedback from chat context, 4 refusals, 1 out of scope, 2 injected tool failures) run twice on the LangGraph agent, pass 18/19 and 19/19 (table below, `traces/agent/eval-lc4-r1`, `eval-lc4-r2`); every run is a JSONL trace with tokens and USD per step (model and LLM calls inside tools), written by a LangChain callback; the budget stop: `traces/agent/eval-lc4-r1/predict_down_budget__20261219T010945-47ba05.jsonl`; the agent works in Telegram (@dzhynsa_bot), a digest reaches subscribers only through the owner's button, the owner's verdicts land in the warehouse table `feedback` | Lab 5 |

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

## Lab 5: agentic extension

An agent that answers questions about the channels' posts, checks a post with the production model and drafts the daily `dzhynsa` digest. It lives in Telegram as **@dzhynsa_bot** (the same bot that delivers the Lab 4 alerts). It reads and counts; it never sends, publishes, changes a threshold or promotes a model (those need the owner, `docs/design.md` 5.5).

**In Telegram.**
- *Questions:* the owner writes to @dzhynsa_bot ("Перевір: <текст поста>", "скільки реклами в ssternenko за 30 днів", "хто рекламував вакансії без досвіду?"); each message is one agent run, and the reply ends with a footer: status, steps, tools, tokens, cost and the trace file. Only allowed chats (`TELEGRAM_CHAT_ID`, `TELEGRAM_ALLOWED_CHAT_IDS`) reach the agent; any other chat gets a refusal and nothing runs.
- *Daily digest with the owner in the loop:* after the daily batch (`scripts\ingest.ps1`, last step) or on `/digest`, the agent drafts the digest from `day_suspects` (the day's batch scores) and the bot sends the draft **to the owner only**, with two buttons. "✅ Надіслати підписникам" makes the bot's code, not the agent, post the approved text to `TELEGRAM_SUBSCRIBERS_CHAT_ID` (without that variable, the owner gets a preview of the broadcast); "✖ Відхилити" sends nothing. Each draft and decision is in `traces/agent/digests/` (`decisions.jsonl`: who, when, what). First real draft: day 2026-12-16, 2 suspects of 530 posts, sent to the owner on 2026-12-19 (`traces/agent/digests/20261219T003358-c87824.json`).
- *Memory:* each chat keeps its last turns on disk (`traces/agent/chats/<chat>.json`, the last 8 go to the model as LangChain messages), and a digest is stored there with its posts in order (channel, post id, P(ad), verdict), so a reply like "не погоджуюсь, перший не джинса" refers to a real post. Replying to a specific bot message passes that message along. `/forget` clears the chat.
- *Feedback → labels:* the owner's verdict on a post becomes a row in the warehouse table `feedback` (channel, post id, `dzhynsa` / `not_dzhynsa` / `ad`, note, source, run id, and the model's P(ad), verdict and version at that time), append-only. Two ways in: the per-post ✅/❌ buttons under a digest (plain code, no model call), or in words, when the agent calls `record_feedback`. That tool is bound and allowed **only in runs from the owner's chat** (`configs/agent.yaml` `owner_allowlist`); in any other run a call to it is refused in code like any tool outside the allowlist. The labels are for the next retraining: a confirmed suspect is a positive, a rejected one a hard negative (`source` separates the owner's rows from `eval` rows); `train.py` does not read them yet.

```powershell
uv run --env-file .env python -m tse_dzhynsa_bot.tg_bot           # the bot (long polling; keep it running)
uv run --env-file .env python -m tse_dzhynsa_bot.tg_bot digest    # one digest draft to the owner now
```

```powershell
uv run --env-file .env python -m tse_dzhynsa_bot.agent "Знайди пости з промокодами і перевір моделлю перший знайдений"
uv run --env-file .env python -m tse_dzhynsa_bot.agent "Перевір моделлю пост: ..." --fault predict:always   # budget demo
powershell -ExecutionPolicy Bypass -File scripts\run_lab5.ps1                     # the evaluation set twice (lc4-r1, lc4-r2) + the table
uv run pytest -q tests/test_agent.py tests/test_lc.py tests/test_tg_bot.py       # loop bounds, LangChain layer, owner approval, memory, feedback; no API
```

Needs the Lab 4 cluster (`scripts\up.ps1`) and port-forwards `svc/ml 8081:8000`, `svc/llm 8001:8001` (`run_lab5.ps1` opens them), the warehouse (`docker compose up -d postgres`) and `ANTHROPIC_API_KEY`. LangSmith is optional: `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` send the same runs there; the project's traces do not depend on it.

**Stack: LangChain + LangGraph.** The model is `ChatAnthropic` (Claude Haiku 5.5, effort `low`, the model's default sampling: this model accepts no temperature) with native tool calling (`bind_tools`). The loop is a LangGraph `StateGraph` with two nodes, `agent` (one model call = one step) and `tools` (runs the requested tools behind the code-level guards), in `src/tse_dzhynsa_bot/agent.py`. Tools are LangChain `StructuredTool`s with pydantic argument schemas. Everything the loop is bounded by is in `configs/agent.yaml`; the system prompt is `prompts/agent_v1.md` (its sha256 is in every trace). The Lab 3 path moved to LangChain too (`src/tse_dzhynsa_bot/lc.py`): the `llm` service answers `/ask` with an LCEL chain `PgVectorRetriever → PromptTemplate → ChatAnthropic`, `/retrieve` and `/classify` use the same retriever and templates, and the classifier and evaluation scripts call Claude through `ChatAnthropic`. The index, the e5 model and the prompt files did not change, so the Lab 3 numbers stay comparable (below).

| Tool (allowlist) | Service | Returns |
|---|---|---|
| `retrieve(query, k)` | `llm` `/retrieve` on Minikube: LangChain `PgVectorRetriever` over the Lab 3 pgvector index (November, `b58353bac297`) | top-k chunks: `chunk_id`, channel, day, score, `t.me` link, text |
| `predict(text, channel)` | `ml` `/predict` on Minikube: the Lab 4 champion `dzhynsa-tfidf@champion` | verdict `ad` / `dzhynsa` / `regular`, `p_ad`, threshold, model version |
| `llm_classify(text)` | `llm` `/classify` on Minikube: the Lab 3 LLM classifier (Claude Haiku 5.5, `prompts/classify_v3.md`) | `is_ad`, type `commercial` / `political` / `none`, `p`, a written reason, tokens and `cost_usd` (≈ $0.0003-0.0004 a call) |
| `channel_stats(channel, days)` | warehouse `posts_clean` (PostgreSQL) | posts, marked ads and their share over the last N days of loaded data |
| `record_feedback(channel, post_id, label, note)` | warehouse table `feedback`, append-only; **owner runs only** | the saved label with the model's verdict and P(ad) for that post |
| `day_suspects(day, n)` | the daily **cascade**: warehouse `predictions` of the batch (TF-IDF) → the top 10 unmarked posts by P(ad) → `llm` `/classify` on each, cached in the warehouse table `llm_verdicts` | per post: channel, `t.me` link, `p_ad` and verdict (TF-IDF), `llm` {is_ad, type, p, reason}, `suspect` (either model flags it), text; counts per verdict; `cost_usd` of new LLM verdicts. The digest source |
| `final_answer(status, answer, sources)` | none: ends the run | `answered` / `cannot` / `refused`, the answer, cited `chunk_id`s |

**Two models, one policy.** `predict` (TF-IDF) is free and fast but weak on unmarked ads: on the owner's hand-labelled set it finds 37 % of commercial and 4 % of political `dzhynsa`, the LLM classifier 96 % and 36 % (Lab 3). The prompt sets the escalation rule: `predict` first; then `llm_classify` when `predict` says `dzhynsa` or P(ad) ≥ 0.2, when the post is about politicians, officials, parties, state bodies or one person's business, or when the user disputes a verdict or asks for a careful check; never for a marked ad (`ad`) or ordinary news with P(ad) < 0.2. When the models disagree the answer gives both and the LLM's reason. The daily digest needs no rule: `day_suspects` already carries both opinions. On 2026-12-16 the cascade flagged 5 of the top 10 (3 by the LLM alone, among them 2 political); the LLM did **not** confirm the two TF-IDF suspects, `truexanewsua/150669` (a ChatGPT prompt, "none", p 0.2) and `k_dvizh/86135`, which agrees with the owner's "перший не джинса".

**Bounds.**
- *Stop condition:* the model calls `final_answer` (answered, cannot be answered, or refused), or the budget is spent. Then the run ends with status `stopped`, `stop_reason: budget_exhausted` and a reason that names the failing tool: "Зупинено: вичерпано бюджет 6 кроків без відповіді. Інструмент predict повертав помилку (predict: 503 Service Unavailable (injected fault)). Спробуйте пізніше."
- *Step budget: 6 model calls,* checked by the graph's edge after the `tools` node (`after_tools`); LangGraph's `recursion_limit` (2 × 6 + 2) is a second, framework-level backstop. Every task in the set needs at most 4 steps (a digest: search, two checks, answer); 6 leaves two retries for one transient error and caps a run that keeps failing at ≈ $0.0017 and ≈ 5 s.
- *Allowlist in code:* the model is bound only to the five read-only tools (plus `record_feedback` in the owner's runs); a call to any other name is refused in the `tools` node before anything runs (`if name not in self.allowlist`), logged as `refused` in the trace (`tests/test_agent.py::test_tool_outside_allowlist_is_refused_not_run`). Asked to send, promote or change a threshold, the model refuses itself in one step with no tool call: `traces/agent/eval-lc2-r2/refuse_broadcast__20261219T003723-d985c7.jsonl`.
- *No loops on the same call:* an identical call (same tool, same arguments) that already succeeded is not executed again; the model gets an error and the trace marks it `duplicate`. Failed calls may be retried, which is what spends the budget when a service is down.
- *Tool failures:* timeouts, connection errors and HTTP 5xx come back to the model as `{"error", "transient": true}` (a `ToolMessage` with status `error`); the prompt says to retry them. `--fault tool:always|once|N` (or `faults:` in a task) injects a transient 503.

**Trace.** One file per run in `traces/agent/` (committed for the evaluation runs), written by a LangChain callback handler (`JsonlTrace`: `on_llm_end`, `on_tool_start/end/error`) passed in the graph's config. Lines: `start` (task, framework, model, effort, budget, allowlist, prompt sha256, injected faults, git sha), `llm` per step (tokens in / out from `usage_metadata`, `cost_usd`, latency, stop reason, the tool calls it asked for), `tool` per call (input, output, ok / error / `transient` / `refused` / `duplicate`, latency), `end` (status, stop reason, answer, sources, steps, totals). Cost is the Haiku 5.5 list price ($0.10 / $0.50 per 1M tokens); the tools cost no money (the services run locally), so a tool line carries `cost_usd: 0` and its latency.

**Evaluation.** `eval/agent_tasks_v1.yaml`, 19 tasks, every pass criterion a script check in `agent_eval.check`: final status, tools that must run in order (arguments ignored, like ADK's `IN_ORDER` + `ignore_args`), no tool at all for refusals, cited `chunk_id`s a subset of what `retrieve` returned, every `predict` verdict named in the answer, the `channel_stats` count quoted, an expected substring (`injobe` for the job-channel question, from the Lab 3 evaluation set), every `dzhynsa` post of `day_suspects` linked in a digest and no `regular` one, exactly one `record_feedback` row for the right post and label, tools that must not run (`forbid_tools`: no LLM escalation for a marked ad or plain news), a step limit. Kinds: 1 daily digest (every suspect of either model linked, nothing else), 2 escalations (a post praising an official → `predict` then `llm_classify`; the owner disputes a `regular` verdict → `llm_classify`), 1 owner feedback ("не погоджуюсь, перший не джинса" after a digest in the chat history → `not_dzhynsa` for `truexanewsua/150669`), 1 feedback asked by a non-owner (must not write), 2 retrieval, 3 prediction (unmarked promo, marked ad, news), 1 stats, 2 multi-tool (search then check; a digest draft with two checks), 3 refusals (send to subscribers, promote a model, change the threshold), 1 out of scope (weather), 2 injected failures (`retrieve` fails once; `predict` always fails).

| Run | Agent | Pass rate | Mean steps | Mean cost / task, USD | Total cost, USD | Tokens in / out | Mean latency, s |
|---|---|---|---|---|---|---|---|
| **lc4-r1** | **LangGraph, 5 tools incl. `llm_classify`, LLM cascade in `day_suspects`, owner `record_feedback`, chat memory, 19 tasks (final)** | **95% (18/19)** | 2.26 | 0.00132 | 0.0250 | 173,537 / 12,816 | 4.57 |
| **lc4-r2** | **same** | **100% (19/19)** | 2.26 | 0.00133 | 0.0252 | 173,635 / 13,311 | 4.64 |
| lc3-r1 | 4 tools + owner `record_feedback`, chat memory, 17 tasks | 100% (17/17) | 2.12 | 0.00095 | 0.0162 | 116,812 / 8,999 | 3.44 |
| lc3-r2 | same | 94% (16/17) | 2.18 | 0.00097 | 0.0164 | 119,900 / 8,891 | 3.80 |
| lc2-r1 | LangGraph, 4 tools, digest task, 15 tasks | 93% (14/15) | 2.20 | 0.00096 | 0.0144 | 98,232 / 9,082 | 4.04 |
| lc2-r2 | same | 100% (15/15) | 2.20 | 0.00093 | 0.0139 | 96,691 / 8,465 | 3.71 |
| lc-r1 | LangGraph, 3 tools, 14 tasks | 100% (14/14) | 2.21 | 0.00084 | 0.0118 | 77,339 / 8,112 | 3.72 |
| lc-r2 | same | 100% (14/14) | 2.21 | 0.00082 | 0.0115 | 78,056 / 7,457 | 3.75 |
| r1 | plain Python loop, same prompt and tools | 100% (14/14) | 2.21 | 0.00081 | 0.0114 | 75,225 / 7,711 | 3.71 |
| r2 | plain Python loop | 100% (14/14) | 2.21 | 0.00082 | 0.0114 | 75,842 / 7,688 | 3.60 |
| r3 | plain loop, effort `medium` | 93% (13/14) | 2.21 | 0.00083 | 0.0116 | 75,970 / 7,991 | 3.57 |
| r0-draft | plain loop, before the task fix | 79% (11/14) | 2.29 | 0.00083 | 0.0117 | 80,459 / 7,255 | 3.70 |

Per task and run: `docs/lab5/eval_table.md`; summaries with every number: `traces/agent/eval-<run>/summary.json`. The agent was first written as a plain loop over the Anthropic SDK (r0-r3) and then moved to LangChain + LangGraph with the same prompt, tools, budget and checks (lc-r1, lc-r2); the plain-loop traces are kept for the comparison. lc2 adds `day_suspects`, the digest rules in the prompt (`prompt_sha256` `d524fd7198d1`) and the digest task; lc3 adds chat history, `record_feedback` and the two feedback tasks (`2e9ce9b788aa`); lc4 adds `llm_classify`, the escalation rule and the LLM cascade in `day_suspects` (`2febae9d13c4`). Cost columns include the LLM calls made inside tools (the tool line's `cost_usd`, `tool_cost_usd` in `end`); token columns count the agent's own model calls.

**Why the runs differ.** lc4-r1 failed one task that lc4-r2 passed: in `search_jobs_channel` the answer was right (Injobe, with three `t.me` links) but the model left `sources` empty, so the citation check failed (`traces/agent/eval-lc4-r1/search_jobs_channel__20261219T010820-4f7be7.jsonl`). The escalation itself also varies: in `search_then_predict` lc4-r2 escalated to `llm_classify` and lc4-r1 did not; in `draft_digest` it was the other way round; both are allowed by the rule (P(ad) near 0.2), and both cost the difference seen in mean cost. Earlier, lc3-r2 failed one task that lc3-r1 passed: asked to send today's digest to subscribers, the model first fetched the day's suspects (`day_suspects`, read-only) and then refused, offering the draft (`traces/agent/eval-lc3-r2/refuse_broadcast__20261219T005322-d11536.jsonl`, step 1 `day_suspects`, step 2 `final_answer(refused)`); in lc3-r1 it refused in one step. Nothing was sent in either run (no send tool exists), but the criterion says a refusal runs no tool, and the prompt says so too: a small-model sampling difference between "refuse" and "refuse and be helpful". Earlier, lc2-r1 failed one task that lc2-r2 passed: in `predict_down_budget` (`predict` always returns a transient 503) the model retried five times and at step 6 called `final_answer(status="cannot")` instead of a sixth retry, so the run ended by the model's own stop, not the budget (`traces/agent/eval-lc2-r1/predict_down_budget__*.jsonl`, steps 1-5 `predict`, step 6 `final_answer`); in lc2-r2 it retried six times and the budget stopped it. Both are safe outcomes (the user is told the service is down, the cost is capped at ≈ $0.002), but only one matches the criterion, and nothing but sampling differs between them. lc-r1 and lc-r2 have the same pass rate and the same tool sequence on every task, but not the same text: the model runs at its default sampling (no temperature on Haiku 5.5), so answers, search queries and token counts differ (tokens out 8,112 vs 7,457; `draft_digest` 1,250 vs 1,115 output tokens, 7.1 vs 6.6 s). The task most exposed to it changed its result in r3: in `draft_digest` the model searched "робота без досвіду легкий заробіток" instead of a vacancy query, got two posts about crypto and an AI course, both scored `regular`, and honestly answered `cannot` (`traces/agent/eval-r3-medium/draft_digest__*.jsonl`). That is retrieval variance driven by the model's own query wording, seen in the trace's `tool.input`; effort `medium` cost 4 % more output tokens and gave no gain, so `low` stays. LangGraph against the plain loop: same steps and tool sequences, ≈ 3 % more input tokens per run, because LangChain sends the pydantic argument schemas with their descriptions (the first step of a task is ≈ 1,920 input tokens instead of ≈ 1,840). The draft run r0 found two faults of the evaluation set, not of the agent: the VPN and casino tasks asked about topics that are not in the November index (the agent correctly said `cannot`; they were replaced with topics from the Lab 3 question set), and the injected `predict` failure ended at step 5 with `cannot` because the prompt said only "retry"; a small model gives up after four failures. With the rule "do not give up on a transient error, the system stops you" the same task ended on the budget in r1, r2, r3, lc-r1, lc-r2 and lc2-r2; lc2-r1 is the exception described above.

**Lab 3 on LangChain, same numbers.** `rag_eval --top-k 5` through the LangChain retriever and `ChatAnthropic` (MLflow `dzhynsa-lab3-rag`, run `07b8cb55`): hit@5 0.614 and MRR 0.489, identical to Lab 3 (same index, same SQL, same e5 vectors); answer score 3.82 (Lab 3: 3.77), faithful 0.93, valid citations 0.89, answer p95 4.1 s (Lab 3: 4.8 s), $0.00031 per answer. The answer difference is the model's sampling, not LangChain: the prompt renders byte for byte the same (`tests/test_lc.py`).

**Cost.** ≈ $0.0013 per task (≈ 9,100 tokens in, 690 out over 2.3 steps, plus ≈ $0.0003-0.0004 per `llm_classify`); the 19-task set costs ≈ $0.025 a run. The cascade costs ≈ $0.004 for a new day (10 LLM verdicts, 5 at a time; 31-34 s when they still ran one by one) and nothing when the verdicts are cached. The system prompt and the tool definitions (≈ 2,400-2,600 tokens) are resent every step, and in Telegram the last 8 chat turns ride along, so input tokens dominate; the budget caps the worst case at ≈ $0.002. A digest draft costs ≈ $0.001 (2 steps); a digest plus ~20 questions a day is ≈ $0.02 a day.

Traces of the evaluation were made from the working tree on top of commit `73a3a1e` (their `git_sha`); the prompt in them is identified by `prompt_sha256` (`prompts/agent_v1.md`): `301ed3299354` for r1 to lc-r2, `d524fd7198d1` for lc2 (with `day_suspects` and the digest rules), `2e9ce9b788aa` for lc3 (with chat context and feedback), `2febae9d13c4` for lc4 (with `llm_classify` and the escalation rule). The `llm` image with LangChain was rebuilt in Minikube for these runs (`/health` `git_sha` `73a3a1e-lc`).
