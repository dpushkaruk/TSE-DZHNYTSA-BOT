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
