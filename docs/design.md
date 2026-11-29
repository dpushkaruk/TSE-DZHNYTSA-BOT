## 1 Overview

Ukrainian Telegram news channels are a major source of news, and some of their posts are paid placements
published without the advertising mark ("джинса"). TSE_DZHYNSA_BOT collects new posts from the most popular public 15 Ukrainian telegram channels once a day and classifies each post into one of three classes: `ad` (the channel marked it as
advertising), `regular`, or `dzhynsa` (not marked ad post, as the model says it reads like an ad). The model learns
what an ad looks like from the ads the channels mark themselves, so no manual labelling is needed: a TF-IDF
baseline, then a fine-tuned multilingual transformer (XLM-R) in Lab 2, then a local LLM that is shown similar posts retrieved from the collected data in Lab 3. The desired
outcome is a weekly list of suspected hidden ads, at least half of which an owner confirms as true, and a
Telegram bot that answers questions about which channels publish them.

## 2 Motivation

**Who consumes the predictions.** Media-monitoring analysts (for example the kind of work IMI and Detector
Media do by hand today), advertisers who want to know how "clean" a channel is before buying a placement, and
readers who want to check a post. In this project the consumer is the owner, through a weekly review list and, from Lab 5, a Telegram bot.

**How often.** About 600 new posts per day (Assumption: 15 channels × 40 posts). Posts are scored once a day; the review list is weekly; the bot can be asked at any time.

**Why a system and not a notebook.** Ad formats, advertisers, promo links and slang change every few weeks, and
channels change how (and whether) they mark ads. A model trained once goes stale, so collection, retraining and
drift monitoring have to run on their own.

**What happens when predictions are wrong.**
- *False `dzhynsa`* (a regular or ad marked post flagged): the reviewer wastes time; if published, an unfair accusation
  against a channel. This is the costly error, so the business metric is precision.
- *Missed `dzhynsa`*: a hidden ad goes unnoticed; nobody is harmed directly, but the channel ranking is too kind.

## 3 Success metrics

| Layer | Metric | Target | Type | How it is measured |
|---|---|---|---|---|
| Business | Precision@20 of `dzhynsa`: share of the week's top-20 suspects the owner confirms (equivalently, false `dzhynsa` ≤ 50 %) | ≥ 50 % | optimizing | weekly review table in PostgreSQL |
| Business | Confirmed `dzhynsa` posts per week | > 10 | satisficing | same review table |
| Model | PR-AUC on `ad` (marked ads with the mark removed vs all other posts), test month | ≥ 0.8 | satisficing | MLflow, every training run |
| Model | Recall on `ad` at the chosen threshold | ≥ 0.80 | satisficing | MLflow |
| Model | Precision on `ad` at the chosen threshold | ≥ 0.70 | satisficing | MLflow |
| System | Freshness: posts of day D are scored by 06:00 Kyiv on D+1 | ≥ 6 of 7 days per week | satisficing | Prometheus, newest scored post at 06:00 |
| System | Nightly DAG success | ≥ 6 of 7 runs per week | satisficing | Airflow run statuses |

Model targets are assumptions until the first baseline run in Lab 2.

## 4 Requirements and constraints

### Functional

| # | Requirement | Caller |
|---|---|---|
| F1 | Collect new posts daily from the channel list; backfill from 2026-06-01 | Airflow `ingest_daily` |
| F2 | Clean, deduplicate, detect and strip ad marks (keeping the mark as the label); a bad batch stops the run | Airflow |
| F3 | Score every post: P(`ad`); assign `ad` by rule if marked, else `dzhynsa` if P ≥ threshold, else `regular` | Airflow → `scorer` |
| F4 | Weekly review list: top-20 `dzhynsa` by probability; the owner marks yes/no | Airflow `review_weekly` |
| F5 | API for the Lab 5 agent: `POST /score`, `GET /search?q=`, `GET /stats?channel=&period=` | agent → `scorer` |
| F6 | Weekly drift report and alerts to the owner | Airflow `monitor_weekly` |


### Non-functional

| Category | Requirement |
|---|---|
| Freshness | Daily batch; predictions at most one day behind the channels. |
| Latency and throughput | ~600 posts/day. Nightly scoring of a day's posts ≤ 10 min (XLM-R on the laptop CPU, Assumption, measured in Lab 2). `/score` p95 ≤ 1 s with XLM-R, ≤ 20 s with the LLM on CPU; `/search` p95 ≤ 500 ms. |
| Availability and fallback | One laptop, no uptime promise. Model cannot load → TF-IDF answers (`model=tfidf`). LLM down → XLM-R answers. |
| Reproducibility | Git commit + DVC data version + MLflow run id; environment pinned by `uv.lock`. |
| Adaptability | New data via the daily DAG; new models via the MLflow alias `champion`; channels and ad-mark patterns in `configs/*.yaml`. |
| Observability without ground truth | `ad` labels are immediate, so model quality is checked weekly. `dzhynsa` truth comes ~1 week later from the review. In between: prediction drift and a per-channel counter of marked ads. |
| Cost and resource ceilings | One Windows laptop, CPU only, 16 GB RAM (Assumption); Minikube 4 GB; XLM-R is fine-tuned on a free Kaggle GPU (T4, 30 h/week); LLM ≤ 4B quantized on CPU (Qwen3-4B Q4 by default). Cloud ≤ 50 USD/month (6.7). |

**Conflict:** freshness vs cost. Running the LLM on every post as it arrives would keep the laptop CPU busy all day, so cost wins: daily batch.

| In scope | Out of scope |
|---|---|
| Text of public Ukrainian channels; classes `ad` / `regular` / `dzhynsa`; TF-IDF, XLM-R and LLM models; API; drift monitoring; retraining. Telegram bot agent in Lab 5. | Russian channels, images and video, comments, private channels, legal verdicts, naming advertisers. |

## 5 Methodology

### 5.1 Problem statement

- **Definition.** As media watchdogs (IMI, Detector Media) use it, `dzhynsa` is any paid material without the ad mark, commercial or political. Political promotion is a subtype, not a separate label; the LLM's `reason` shows it during review.
- **Framing.** Binary classification "does this post read like an ad", trained on marked ads with the mark removed, then applied to unmarked posts. Output: marked → `ad`; unmarked and P ≥ threshold → `dzhynsa`; otherwise `regular`.
- **Rejected framing.** Three classes on hand labels (LLM silver + human gold): hidden ads are hard to recognise even for people, so the labels would be noisy and expensive.
- **LLM component (Lab 3).** The LLM solves the same task as the Lab 2 baseline: "is this post an ad?" on the same label (the channel's own mark, cut from the text), the same test month and the same metrics (PR-AUC, precision, recall, F1), logged in the same MLflow experiment, so it is compared with TF-IDF directly. In the product it is the second stage of a cascade: TF-IDF scores every post, the LLM re-checks only unmarked posts with a high P(ad) and writes the `reason` shown in the owner's digest.
- **Retrieval (Lab 3).** A vector index over our own posts. The LLM answers questions from the retrieved posts and cites them by `chunk_id`; in the product this is the evidence in the digest ("the same text was marked as an ad in channel X on day Y") and the search tool of the Lab 5 agent. The same index finds unmarked copies of marked ads for the hand-labelled `dzhynsa` seed set (5.4). **Corpus:** the text of the posts themselves (`posts_clean`, posts of at least 40 characters, ad mark removed) from the 14 public channels of 5.2: November 2026 = 15,070 posts (the evaluated index), June to November = 101,237 posts. The posts are public; the raw data is versioned with DVC (5.2), not committed.

### 5.2 Data

| Item | Decision |
|---|---|
| Sources | 14 public Ukrainian channels (news and political, "Труха" / "Інсайдер UA" kind), Telethon with a separate account; list in `configs/channels.yaml`. Fields: channel, id, date, text, views, forwards, forward source, links, edit date. No media. |
| Arrival | Backfill 2026-06-01..2026-10-27 (`make backfill`; ~5 months keep the laptop disk small), then daily (`make collect`, re-reads the last 3 days for edits). |
| Batch grain | one Kyiv day: `data/raw/<channel>/<YYYY-MM-DD>.jsonl.gz`, rewritten whole and sorted by id, so the same day gives the same bytes. The DAG run's logical date picks the day. |
| Data version | DVC md5 of `data/raw` (in `data/raw.dvc`), remote MinIO `s3://dvc`; logged as `data_version` on every MLflow run. |
| Split | Train 2026-06..08, validation 2026-09, test 2026-10-01..27; live from 2026-10-28. |
| Formats | Raw JSONL.gz (DVC → MinIO); clean posts in PostgreSQL `posts_clean`, features in `features` (one row per post and `feature_version`); predictions, reviews and full-text index in PostgreSQL. |
| Training vs serving | Training: full history, labels, point-in-time channel stats from the Feast offline store. Serving: the new post (mark removed) plus `channel_stats` from the Feast online store, no labels. |

| Label | Source | Delay | Use |
|---|---|---|---|
| `ad` | the channel's own mark (`#реклама`, "на правах реклами", "партнерський матеріал"; regexes in `configs/ad_marks.yaml`), cut from the text | immediate | training, test, weekly check |
| `dzhynsa` confirmed | owner's yes/no on the weekly top-20 | ~1 week | business metric, threshold, training (yes → positive, no → hard negative) |
| `dzhynsa` seed set | ~50 clear hidden ads collected by the owner before Lab 2 | once | test of transfer, never trained on |

**Will a model trained on marked ads find unmarked ones?** Not guaranteed. Safeguards: (1) the weekly review feeds back into training; (2) recall on the seed set is checked before launch; (3) top TF-IDF features are inspected for leftovers of the mark; (4) the LLM's system prompt describes `dzhynsa` directly.

**Checklist.** Time axis: every post has a timestamp. History: ~5 months, holdout = October 1-27 (test), September (validation). Label delay: `ad` immediate, `dzhynsa` ~1 week. Text corpus: the posts themselves (Lab 3 retrieval). Risk: channels that rarely mark ads are replaced after the Lab 2 count.

### 5.3 Techniques

| Model | Lab | What it is | Role |
|---|---|---|---|
| Hand rule | 2 | `ad` if the post has a promo code, a phone number, a shop or bot link, or words like «знижка», «замовляй», «переходь за посиланням» | rule baseline the trained models must beat |
| TF-IDF + logistic regression | 2 | word and character n-grams | baseline to beat; fallback in serving |
| XLM-R | 2 | `xlm-roberta-base` fine-tuned as a binary classifier in a Kaggle notebook on a T4 GPU (max length 256, batch 16), weights imported into MLflow, inference on CPU | main model |
| LLM | 3 | Claude Haiku 5.5 (`claude-haiku-5-5`) through the Anthropic API, `effort: low`, with the versioned prompt `prompts/classify_v2.md`: definition and signs of an ad (call to action, prices, promo codes, contacts, one-sided praise, press-release tone), plus "the channel's own footer and self-promotion are not ads"; returns JSON `{is_ad, p, reason}`. Few-shot variant: 2 nearest marked ads + 2 nearest non-ads from the train months by e5 similarity | second stage of the cascade (unmarked posts with high P(ad)); explains its answer |

All models are compared on the same test month; the best becomes `champion`. Prompts are files in `prompts/`; the sha256 of each prompt file is logged on every LLM run. Lab 3 compares on one fixed test sample: prompt v1, prompt v2, prompt v2 + retrieved examples, and the TF-IDF champion (results in 7.2).

| Feature | Training source | Serving source |
|---|---|---|
| `text_clean` (post with the ad mark cut) | Feast `post_features` (warehouse `features`), or `build_features()` on DVC raw | the request text (`/score`) or the new post in `posts_clean`, same function |
| `n_links`, `has_invite_link`, `has_promo_code`, `has_phone`, `text_len`, `is_forward`, `hour_of_day` | Feast `post_features` (same function wrote them) | `post_level_features()` on the request itself; regexes in code, version = `feature_version` |
| `channel_ad_rate_30d` (share of marked ads in the channel's previous 30 days, today excluded) | Feast `channel_stats`, point-in-time join on the post time | Feast online store (`feast_online` schema), materialized by `ingest_daily` for each day |
| `rag_chunks` vectors (retrieval only, Lab 3) | `posts_clean` → 800-character chunks → multilingual-e5-small vectors in pgvector (`make index`) | the same table; the question is embedded by the same model; `index_version` ties the served index to the evaluated one |

**Retrieval (Lab 3).** Every setting is in `configs/rag.yaml`: corpus (`posts_clean` from a start date, posts of at least 40 characters), chunking (800 characters, 100 overlap: most posts fit in one chunk), embedding (`intfloat/multilingual-e5-small` as ONNX on CPU, Ukrainian and Russian, 384 dimensions, "passage: " / "query: " prefixes, no torch), `top_k` 5, and the LLM (provider, model, address). The corpus, chunking and embedding sections hash into `index_version`; every chunk row carries it, so an index built with other settings never mixes with the evaluated one. Search is exact cosine distance in pgvector (no ANN index: about 100k vectors scan in well under a second). Two indexes exist: November 2026 (15,070 posts, 16,553 chunks, `b58353bac297`), which the evaluation questions are about, and June to November (101,237 posts, 109,216 chunks, `71b41070a013`) for the corpus-size comparison and the Lab 5 agent. The answer prompt `prompts/answer_v1.md` tells the LLM to answer only from the retrieved chunks, cite them as `[chunk_id]` and say when the answer is not there.

Training and the DAG call the same `features.py`. Feast (`feature_repo/`) sits on top of the `features` table: entities `channel` and `post` (`post_id`), feature views `post_features` (offline only) and `channel_stats` (offline + online), feature service `dzhynsa_v1`. `train.py --source feast` reads the training set with `get_historical_features` (point-in-time: a post sees only the channel rate known at its own time); `scorer` computes the post features from the request and reads `channel_ad_rate_30d` with `get_online_features`. The Feast training set matches the one rebuilt from DVC raw, column by column (checked on synthetic data).

### 5.4 Experimentation and validation

| Item | Decision |
|---|---|
| Split | by time: train 2026-06..08, validation 09, test 2026-10-01..27 (`train.py`); a random split would put reposts of the same ad on both sides |
| Baseline | the hand rule and TF-IDF + LR are logged as two MLflow runs on the same test month and compared side by side in the README |
| Reproduction | `make reproduce` checks out the champion's `git_commit`, pulls its `data_version` with DVC, retrains; test PR-AUC must match within ±0.01 |
| Offline metric | PR-AUC on `ad`, plus recall and precision at the threshold; recall on the seed set; all in MLflow |
| `dzhynsa` threshold | set on validation so `ad` precision ≥ 0.70, then tuned from the review |
| Promotion | new PR-AUC ≥ current, recall drop ≤ 0.05, seed-set recall not lower; owner confirms |
| LLM classifier (Lab 3) | API calls run one by one, so the LLM sees a fixed stratified sample of the test month: all marked ads (95) + random unmarked posts, 1,000 posts, seed 0. The TF-IDF champion is scored on the same rows in the same MLflow run (`tfidf_same_sample_*`). Ads are ~10 % of the sample instead of ~0.5 % in real traffic, so precision here is higher than in production |
| Prompt versions | prompt files in `prompts/`, `prompt_<role>_sha256` logged on every run; v1 → v2 is one MLflow comparison |
| Retrieval eval set | `eval/questions_v1.yaml`: 44 paraphrased questions (19 about ads, 25 about news) over November posts, each with its relevant post ids and a reference answer; written by an LLM, reviewed by the owner (Assumption: review in progress); its sha256 is logged |
| Retrieval metrics | hit@k and MRR@k computed in code on post level (several chunks of one post count once) |
| Answer metrics | LLM judge `prompts/judge_v1.md`: score 1-5 against the reference and a `faithful` flag; `citation_valid_rate` = answers whose cited chunks were all retrieved. The judge is checked against ~20 owner-rated answers (`human_score` column; Assumption: in progress) |
| Sweep | `top_k` 3 / 5 / 10, one MLflow run each (experiment `dzhynsa-lab3-rag`); the same questions on the small and the full index |
| `dzhynsa` seed set | `mine_dzhynsa.py` collects 447 unmarked candidates from five sources (near-copies of marked ads found in pgvector, LLM positives, top TF-IDF, promo / phone / invite signals, named brands and people); the owner labels yes / no / unsure; test only, never trained on (Assumption: labelling in progress) |

### 5.5 Human in the loop

The owner reviews the weekly top-20 (answers become labels), acts on alerts (retrain, change threshold, replace a channel), approves promotion by moving the MLflow alias, and can override any prediction (`source=manual`).

## 6 Implementation

### 6.1 High-level design

The diagrams use the component names of 6.2. Orange marks on the data flow: version point, quality gate, train/serve split.

![System context](diagrams/system-context.svg)

![Data flow](diagrams/data-flow.svg)

![Deployment](diagrams/deployment.svg)

Retrieval and LLM (Lab 3): the index path builds `rag_chunks` from `posts_clean`; the query path embeds the question with the same model, finds the `top_k` chunks, and Claude Haiku answers from them with citations; the judge and every metric land in MLflow.

![Retrieval and LLM](diagrams/retrieval.svg)

### 6.2 Infra

| Component | Local reference | Role | From | AWS equivalent |
|---|---|---|---|---|
| MinIO | `pgsty/silo:RELEASE.2026-09-16T00-00-00Z` | raw, Parquet, DVC remote, MLflow artifacts | Lab 2 | Amazon S3 |
| DVC | 3.67.1 + dvc-s3 3.3.0 | versions of raw data and labels | Lab 2 | S3 remote |
| PostgreSQL | 16 + pgvector 0.8 (image `pgvector/pgvector:pg16`) | databases `warehouse` (`posts_clean`, `features`, predictions, `rag_chunks` vector index, later reviews), `airflow`, `mlflow` | Lab 2, pgvector Lab 3 | Amazon RDS (pgvector) |
| Airflow | 3.3.1, LocalExecutor | `ingest_daily`: collect → extract → validate → transform → load → build_features → quality_check → materialize (Feast online) (Lab 2; scoring added in Lab 4); later `train_monthly`, `review_weekly`, `monitor_weekly` | Lab 2 | Amazon MWAA |
| Feast | 0.66.0, offline store and online store = PostgreSQL `warehouse` (schema `feast_online`), file registry `feature_repo/data/registry.db` | point-in-time training sets, online `channel_stats` for `scorer` | Lab 2 | SageMaker Feature Store |
| MLflow | 3.16.1, backend PostgreSQL, artifacts MinIO `s3://mlflow` (proxied by the server) | runs, metrics, registry (`dzhynsa-tfidf@champion`) | Lab 2 | SageMaker with MLflow |
| Embeddings | `intfloat/multilingual-e5-small`, ONNX + onnxruntime on CPU | index and query vectors | Lab 3 | SageMaker endpoint |
| LLM API | Claude Haiku 5.5 through the Anthropic API; provider, model and address in `configs/rag.yaml`; Ollama `qwen3:4b-instruct` stays as a local fallback | LLM classifier and answers (Lab 3), agent's LLM (Lab 5) | Lab 3 | Amazon Bedrock (Claude) |
| scorer | FastAPI image | `/score`, `/search`, `/stats` | Lab 2 task, Lab 4 service | EKS + ECR |
| Evidently | in `monitor_weekly` | drift report | Lab 4 | SageMaker Model Monitor |
| Prometheus, Grafana | Prometheus, Grafana | metrics, dashboards, alert rules | Lab 4 | CloudWatch |
| Registry | Minikube built-in | `scorer` image by commit | Lab 4 | Amazon ECR |
| Alerts | Telegram via Grafana | alerts and the weekly review list | Lab 4 | Amazon SNS |
| Agent | Telegram bot, Claude Haiku with tool calling | builds and sends the digest using `/score`, `/search`, `/stats` | Lab 5 | Bedrock + EC2 |

Cluster: Minikube 1.33.1 (Kubernetes 1.30.0, 4 GB) ≈ Amazon EKS; only `scorer` and monitoring run in it, the rest in Docker Compose (`make up`: postgres, minio, mlflow, airflow). Tooling: uv, ruff, pre-commit, GitHub Actions.

### 6.3 Performance

Nightly run starts at 01:00 Kyiv and must finish by 06:00. Batch for scoring (a weekly review needs only daily freshness); online only for the agent's API calls.

| Step | Budget |
|---|---|
| Telethon collection, 14 channels | 10 min |
| Clean, dedup, strip marks, quality gate, features, search index | 5 min |
| XLM-R scoring of ~600 posts (CPU) | ≤ 10 min |
| Index refresh: embed the day's ~600 new posts on CPU (measured 16-38 chunks/s) | 1 min |
| LLM (Lab 3+): only unmarked posts with P(ad) ≥ 0.2, ~100 calls × ~1 s (Claude Haiku, p95 2.2 s) | 3 min |
| **Total** | **≤ 30 min** |

**LLM latency, measured in Lab 3** (Claude Haiku 5.5, `effort: low`, calls one by one from the laptop; the first call of each run is logged as the cold one):

| Run | Calls | p50, s | p95, s | Cold, s | Tokens in / out per call | USD per call |
|---|---|---|---|---|---|---|
| Classifier zero-shot, prompt v1 | 1,000 | 1.26 | 2.77 | 1.63 | 601 / 142 | 0.00013 |
| Classifier zero-shot, prompt v2 | 1,000 | 1.02 | 2.15 | 1.68 | 807 / 92 | 0.00013 |
| Classifier few-shot, prompt v2 | 1,000 | 1.10 | 2.32 | in MLflow | in MLflow / 99 | 0.00020 |
| RAG answer, `top_k` 3 / 5 / 10 | 44 each | in MLflow | 4.0 / 4.8 / 4.8 | in MLflow | in MLflow | in MLflow |

Indexing on the laptop CPU: November (16,553 chunks) ≈ 25 min; June to November (109,216 chunks) 117 min (7,000 s, 16 chunks/s on average; longer chunks come last).

**Local model vs API.** The same calls on the laptop CPU with `qwen3:4b-instruct` in Ollama: prompt 33.6 tokens/s, generation 14.6 tokens/s, 25-30 s per post, cold start 183 s (the `qwen3:4b` thinking variant took ~80 s per post). The 1,000-post sample would take ~8 h and block the laptop; through the API it took 20-25 min. That decided Lab 3; the client takes either provider from the config, so a GPU server with vLLM or Ollama can replace the API without code changes.

Monthly training: TF-IDF in minutes on CPU; XLM-R on a subsample ≤ 1 h on the Kaggle T4 GPU (Assumption, measured in Lab 2); the training Parquet is uploaded as a private Kaggle dataset named by its DVC version, and `make import-xlmr` logs the notebook's model and metrics into the local MLflow with that data version and the commit.

### 6.4 Security

| What | How |
|---|---|
| Secrets (Telegram keys and session, bot token, DB and MinIO passwords) | git-ignored `.env` (`.env.example` has only local defaults; Telegram keys stay with the owner, the DAG never needs them); Kubernetes Secrets from Lab 4; AWS Secrets Manager in the cloud |
| Who may call `scorer` | only inside the cluster or via port-forward (Airflow, the agent) |
| Web UIs (Airflow, MLflow, Grafana) | localhost, password |
| Collector account | separate Telegram account |

### 6.5 Data privacy

| What | How |
|---|---|
| Personal data | public posts only; no comments, subscribers or media |
| Defamation | a `dzhynsa` label is a suspicion; nothing published without the owner's review; the bot says "suspected" and gives the reason |
| Retention | raw posts for the course + 12 months (DVC); predictions 12 months; deleted posts marked deleted |
| Terms | non-commercial study; raw data never published |

### 6.6 Monitoring and alarms

Logged per post: `post_id`, channel, date, has_mark, P(`ad`), class, `model_version`, LLM reason.

| # | Check | Metric | Alert when | Action |
|---|---|---|---|---|
| 1 | System works | DAG status, newest scored post, `scorer` errors and p95 | DAG failed or late; no posts from yesterday; errors > 1 % | rerun or roll back |
| 2 | Data is sane | quality gate + marked ads per channel | a check fails; a channel's marked-ad count changes > 2× | fix source or drop the channel |
| 3 | Model still recognises ads | recall and PR-AUC on the week's marked ads | recall < 0.70 or PR-AUC < 0.80 | retrain, owner approves |
| 4 | `dzhynsa` flags are useful | precision@20 from the review | < 40 % two weeks in a row | raise threshold or retrain |
| 5 | Prediction drift | share of posts predicted as ads vs previous 4 weeks (Evidently) | change > 2× | check examples |

Retraining: monthly, plus when check 3 or 5 fires.

### 6.7 Cost

AWS on-demand list prices, us-east-1, 730 h/month (Assumption: re-check in the AWS Pricing Calculator).

| Where | What | USD/month |
|---|---|---|
| Laptop | Airflow, Telethon, MinIO, PostgreSQL + pgvector, MLflow, e5 embeddings, TF-IDF training, monitoring | electricity ≈ 3 |
| Kaggle | XLM-R fine-tuning on a T4 GPU, free tier | 0 |
| EC2 t4g.medium | `scorer` (XLM-R on CPU), Lab 5 bot, small copy of predictions and search index | 30 |
| S3 | nightly backups, DVC remote copy | 1 |
| Claude API (Haiku 5.5, $0.10 / $0.50 per 1M input / output tokens) | cascade: ~100 posts/day × ~900 tokens, digest explanations, Lab 5 agent | ≈ 1 |
| CloudWatch | 2 alarms | 1 |
| **Total** | | **≈ 33** |

**LLM: local vs API.** Measured cost of Lab 3: $0.13 per 1,000 classified posts (zero-shot), $0.20 with few-shot examples; all Lab 3 runs together ≈ $0.6. In production the cascade sends ~100 posts a day, ≈ $0.4 a month; even every post (~750 a day) would be ≈ $3 a month, and the Batch API halves that for the nightly run. A local model costs no money but ~8 h of laptop CPU per 1,000 posts (6.3) and cannot run while the laptop is off; a GPU instance for vLLM (g5.xlarge ≈ $730 a month on demand) is far above the API at this volume. Prices are list prices (Assumption: re-check before launch).



### 6.8 Integration points

| Party | Contract |
|---|---|
| Telegram channels (upstream) | post fields as in 5.2; no SLA; FloodWait limits |
| Collector → pipeline | one JSONL.gz per channel and day with `channel`, `id`, `date`, `text` required; `validate` fails on a missing column, `quality_check` on too few rows or channels, too many empty texts, ad share > 0.5 (`configs/quality.yaml`) |
| Pipeline → training and `scorer` | `features` table keyed by (`channel`, `id`, `feature_version`), read through Feast feature service `dzhynsa_v1`; MLflow model `dzhynsa-tfidf@champion` with tags `data_version`, `git_commit`, `threshold` |
| Weekly review (labels) | 20 posts/week, yes/no, stored with threshold and model version |
| Lab 5 agent (downstream) | `/v1/score {text}` → `{class, p_ad, reason}`; `/v1/search?q=&channel=` → posts with `t.me` links; `/v1/stats?channel=&period=` → counts per class |
| Alerts (downstream) | Telegram message: signal, value, threshold, link to the report |

### 6.9 Risks and uncertainties

| Risk | Mitigation |
|---|---|
| Channels rarely mark ads | count marks per channel in Lab 2, replace channels with ~0 |
| Model does not transfer from marked to unmarked ads | review feedback loop, seed-set recall, LLM system prompt; precision@20 shows it in 2 weeks |
| Political `dzhynsa` learned worse (marked ads are mostly commercial) | political signs in the system prompt; stated limitation |
| Model learns channel style | per-channel F1; no `channel_id` feature |
| Mark missed by the regex | review false `dzhynsa`, extend `ad_marks.yaml` |
| Unfair accusation | "suspected" wording, owner review |
| Collector banned | separate account, one pass a day, FloodWait backoff |
| LLM breaks JSON | schema check, retry, fall back to XLM-R |
| Laptop off at night (travel) | Airflow `catchup`, Telethon resumes from the last id |
| No local GPU; Kaggle quota or session limits | training on a subsample, checkpoints saved; DistilBERT multilingual as fallback; TF-IDF stays the fallback in serving |
| LLM slow on CPU | only posts with P ≥ 0.2; Qwen3-1.7B if 4B is too slow |

## 7 Appendix

### 7.1 Alternatives

| Alternative | Why rejected |
|---|---|
| LLM silver + human gold for three classes | noisy, hundreds of posts to check by hand |
| LLM on every post | cheap through the API (≈ $3/month) but adds latency and an API dependency for posts TF-IDF already rejects; cascade instead |
| Local Qwen3-4B via Ollama as the main LLM | measured 25-30 s per post and a 183 s cold start on the laptop CPU (6.3); kept in `configs/rag.yaml` as the offline fallback |
| Few-shot examples in the classifier prompt | did not beat zero-shot with prompt v2 (F1 0.784 vs 0.824) and cost 60 % more tokens |
| TF-IDF as the only model | misses new phrasings; kept as baseline and fallback |
| Russian channels (legal `erid` mark) | clean labels, but not the owner's market |
| BM25 (PostgreSQL full text) instead of vectors | does not match paraphrases (Ukrainian / Russian, different word forms); kept as a candidate for hybrid search to fix the drop on the full corpus (7.2) |
| vLLM | needs a GPU; Ollama runs on CPU |

### 7.2 Experiment results

Test 2026-10-01..27, MLflow experiment `dzhynsa-lab2`. Data: 14 channels, 2026-06-01..10-27, 113,761 posts (85,367 with text, 483 marked ads), DVC `data_version` `7cb3535292c351068d6c6da584d5a45b.dir`. Train Jun-Aug, val Sep, test Oct.

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Hand rule | 0.005 | 0.005 | 0.758 | 0.010 |
| TF-IDF + LR | **0.749** | **0.644** | **0.684** | **0.663** |

The rule finds most ads but flags almost everything, so its precision is near zero; TF-IDF + LR is the Lab 2 baseline. Registered as `dzhynsa-tfidf` v1 `@champion` (run id, git commit and data version are kept as MLflow tags). Reproduction from that commit and data version gave PR-AUC 0.7494 vs 0.7494 (diff 0.0000, tolerance 0.01).

**Lab 3: LLM classifier** (same MLflow experiment `dzhynsa-lab2`). Fixed test sample: 1,000 posts of 2026-10-01..27 (all 95 marked ads + 905 random unmarked, seed 0); TF-IDF champion scored on the same rows in the same run. LLM = Claude Haiku 5.5.

| Model | Prompt (sha256) | PR-AUC | Precision | Recall | F1 | Cost, USD | Run |
|---|---|---|---|---|---|---|---|
| LLM zero-shot | `classify_v1.md` (`d4977ceedf97`) | 0.831 | 0.294 | 0.958 | 0.450 | 0.13 | `68ff8f5d` |
| LLM zero-shot | `classify_v2.md` (`a15d0f608184`) | 0.863 | 0.722 | **0.958** | **0.824** | 0.13 | `2c39d727` |
| LLM few-shot (4 examples) | `classify_v2.md` (`a15d0f608184`) | 0.861 | 0.664 | **0.958** | 0.784 | 0.20 | `a44c527d` |
| TF-IDF + LR (champion) | none | **0.963** | **0.970** | 0.684 | 0.802 | 0 | same runs |

- Prompt v1 flagged the channels' own footer ("Підписатися", "Надіслати новину" with a bot link) as advertising: 218 false positives, 101 of them in one channel. Prompt v2 adds one rule about the footer and self-promotion: precision 0.29 → 0.72 at the same recall. The prompt hash makes that change visible in MLflow.
- The LLM finds almost every marked ad (recall 0.96 vs 0.68) but ranks them worse (PR-AUC 0.86 vs 0.96). TF-IDF stays the champion; the LLM is the second stage for unmarked high-P(ad) posts, where its recall and its `reason` matter.
- Several "false positives" are unmarked promotions (a retailer's discount post in two channels, a mobile operator's press release, an online shop's "limited batch"): exactly the `dzhynsa` the project looks for. They went into the seed-set candidates.

Run ids in the Lab 3 tables are the ids of the first runs; they were logged to a local MLflow store by mistake and copied to the tracking server with `scripts/migrate_mlflow.py`, where each copy carries the original id in the tag `migrated_from`.

**Lab 3: retrieval and answers** (MLflow experiment `dzhynsa-lab3-rag`). Eval set `eval/questions_v1.yaml` (44 questions, sha256 `acd6ae780696`), answer prompt `answer_v1.md` (`f6afbc10c130`), judge prompt `judge_v1.md` (`3011a67f884d`); answers and judge: Claude Haiku 5.5. Index: November, `b58353bac297`.

| `top_k` | Hit rate@k | MRR@k | Answer score (1-5) | Answer p95, s | Run |
|---|---|---|---|---|---|
| 3 | 0.545 | 0.473 | 3.82 | 4.0 | `8be75ac9` |
| 5 | 0.614 | 0.489 | 3.77 | 4.8 | `def20154` |
| 10 | 0.659 | 0.496 | **3.89** | 4.8 | `06db1290` |

| Corpus (retrieval only) | Posts / chunks | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|
| November (`b58353bac297`) | 15,070 / 16,553 | 0.545 | 0.614 | 0.659 | 0.496 |
| June to November (`71b41070a013`) | 101,237 / 109,216 | 0.341 | 0.432 | 0.545 | 0.332 |

- `top_k` barely changes the answer score (3.77-3.89): more context raises hit rate slightly but the answer does not improve. `top_k` 5 stays the default.
- Low answer scores are retrieval misses: on questions whose post was not retrieved the model answers "not in the context" and cites nothing instead of inventing an answer. 15 of 44 questions miss the top 10; part of them are badly phrased questions (the owner's review fixes those).
- A 6.7× larger corpus drops hit@10 from 0.66 to 0.55: news repeats (alerts, the same topics), and similar posts from other months push the right one down. Next steps: a date filter when the question names a period, hybrid search with PostgreSQL full text, a reranker or a larger embedding model.
**Lab 3: hand-labelled `dzhynsa` set** (MLflow experiment `dzhynsa-gold`, `python -m tse_dzhynsa_bot.gold_eval`). `data/gold/dzhynsa_gold_v1.csv`: 447 unmarked posts found by `mine_dzhynsa` (entity list, TF-IDF top, LLM positives, near-copies of marked ads, promo signals) and labelled by the owner: 152 commercial paid posts (`ad`), 56 political paid posts (`pol`), 239 not paid (`no`). Recall is per type; "false flags" = share of `no` posts flagged; precision and PR-AUC treat `ad` + `pol` as positive.

| Model | Prompt (sha256) | Recall ad | Recall pol | False flags on no | Precision | PR-AUC | Run |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR (champion) | none | 0.37 | 0.04 | **0.03** | **0.88** | 0.81 | same runs |
| LLM zero-shot | `classify_v2.md` (`a15d0f608184`) | **0.97** | 0.12 | 0.14 | 0.82 | 0.88 | `5a71ea67` |
| LLM zero-shot | `classify_v3.md` (`c8f4ebbbe1de`) | 0.96 | **0.36** | 0.14 | 0.83 | **0.92** | `8d299e9a` |

- Both models learned "advertising" from the channels' own marks, which are commercial only, so political paid posts are almost invisible to TF-IDF (0.04) and to the v2 prompt (0.12).
- Prompt v3 describes political paid posts (one-sided praise or attack, anonymous "sources", mass-mailing wording) and adds a `type` field: recall on `pol` 0.12 → 0.36 with the same false-flag rate. Political `dzhynsa` stays the hardest case and the main target for the next prompt and for owner reviews.
- On unmarked posts TF-IDF misses most commercial paid posts (0.37) while the LLM finds 0.96: this is why the LLM is the second stage of the cascade.
- Bias: candidates were mined partly by TF-IDF and the LLM, so their recall here is optimistic; posts neither source surfaced are missing from the set. The set is small (56 `pol`), so differences of a few points are noise.

- Judge agreement with the owner's ratings is pending (Assumption, 5.4).

### 7.3 Performance benchmarks

Placeholder: Lab 4.

### 7.4 Milestones

- **Lab 2:** Telethon backfill and daily DAG, DVC, quality gate, ad-mark labels, TF-IDF and XLM-R in MLflow.
- **Lab 3:** pgvector index with e5 embeddings, Claude Haiku classifier and answers with versioned prompts, evaluation set, cost and latency (done; 7.2).
- **Lab 4:** `scorer` on Minikube, Evidently, Prometheus/Grafana alerts, an injected drift that reaches the owner.
- **Lab 5:** Telegram bot agent (Claude Haiku with tool calling) that builds the `dzhynsa` digest from `/score`, `/search`, `/stats` and sends it to subscribers.

### AI usage

AI assistants (Claude) were used to discuss design options and draft this document and the repository.
