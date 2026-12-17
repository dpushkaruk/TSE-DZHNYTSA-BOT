"""ingest_daily: one Kyiv day of posts, from the raw files to the feature table.

The batch is the run's logical date (= data interval start), never the current time.
The first task, collect, downloads that day from Telegram into data/raw (Telethon,
keys and collector.session from the mounted project). Without keys, or with
collect=False / another raw_dir (e.g. the bad-batch fixture), it is skipped and the DAG
reads the files already in data/raw (`dvc pull`). Every load replaces its day: safe to rerun.
"""

from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.sdk import dag, get_current_context, task
from airflow.timetables.interval import CronDataIntervalTimetable

PROJECT = Path("/opt/project")
STAGING = Path("/opt/airflow/staging")  # inside the container, not the repo


def batch_day():
    # With CronDataIntervalTimetable the logical date is the start of the data
    # interval for scheduled runs; manual runs get only a logical date, so key on it.
    return get_current_context()["logical_date"].in_timezone("Europe/Kyiv").date()


def staging(day, name):
    p = STAGING / day.isoformat()
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}.parquet"


@dag(
    schedule=CronDataIntervalTimetable("@daily", timezone="Europe/Kyiv"),
    start_date=pendulum.datetime(2026, 1, 1, tz="Europe/Kyiv"),
    catchup=False,
    max_active_runs=1,
    params={"raw_dir": str(PROJECT / "data" / "raw"), "collect": True},
    default_args={"retries": 0},
    tags=["lab2"],
)
def ingest_daily():
    # one collect at a time: a Telegram account should not run parallel sessions
    @task(max_active_tis_per_dag=1, retries=2, retry_delay=timedelta(minutes=1))
    def collect() -> None:
        import asyncio
        import os
        import shutil
        import tempfile

        import yaml
        from dotenv import load_dotenv

        from tse_dzhynsa_bot.collect import collect as collect_days

        day = batch_day()
        params = get_current_context()["params"]
        raw_dir = Path(params["raw_dir"])
        load_dotenv(PROJECT / ".env")
        if not params["collect"] or raw_dir != PROJECT / "data" / "raw":
            print(f"collect {day}: skipped (collect={params['collect']}, raw_dir={raw_dir})")
            return
        if not os.environ.get("TG_API_ID"):
            print(f"collect {day}: skipped, no TG_API_ID in .env; using files in {raw_dir}")
            return
        cfg = yaml.safe_load((PROJECT / "configs" / "channels.yaml").read_text(encoding="utf-8"))
        # SQLite locking is unreliable on a Windows bind mount, so the task works on a
        # private copy of the session file (Telethon adds the .session suffix)
        tmp = Path(tempfile.mkdtemp()) / "collector"
        src = PROJECT / (os.environ.get("TG_SESSION", "collector") + ".session")
        shutil.copy(src, tmp.with_suffix(".session"))
        os.environ["TG_SESSION"] = str(tmp)
        try:
            counts = asyncio.run(collect_days(cfg["channels"], day, day, raw_dir))
        finally:
            shutil.rmtree(tmp.parent, ignore_errors=True)
        print(f"collect {day}: {sum(counts.values())} posts from {len(counts)} channels")

    @task
    def extract() -> int:
        from tse_dzhynsa_bot.features import read_raw_day

        day = batch_day()
        df = read_raw_day(Path(get_current_context()["params"]["raw_dir"]), day)
        df.to_parquet(staging(day, "raw"), index=False)
        print(f"extract {day}: {len(df)} raw posts")
        return len(df)

    @task
    def validate() -> None:
        import pandas as pd

        from tse_dzhynsa_bot.features import validate_raw

        validate_raw(pd.read_parquet(staging(batch_day(), "raw")))

    @task
    def transform() -> int:
        import pandas as pd

        from tse_dzhynsa_bot.features import clean

        day = batch_day()
        df = clean(pd.read_parquet(staging(day, "raw")))
        df = df[df["day"] == day]
        df.to_parquet(staging(day, "clean"), index=False)
        return len(df)

    @task
    def load() -> int:
        import json

        import pandas as pd

        from tse_dzhynsa_bot import warehouse as wh

        day = batch_day()
        df = pd.read_parquet(staging(day, "clean"))
        df["links"] = df["links"].map(lambda v: json.dumps(list(v)))
        eng = wh.engine()
        wh.init(eng)
        n = wh.replace_day(eng, "posts_clean", day, df)
        print(f"load {day}: posts_clean has {n} rows for the day")
        return n

    @task
    def build_features() -> int:
        from tse_dzhynsa_bot import warehouse as wh
        from tse_dzhynsa_bot.features import FEATURE_VERSION
        from tse_dzhynsa_bot.features import build_features as build

        day = batch_day()
        eng = wh.engine()
        # 30 days of history so channel_ad_rate_30d is point-in-time
        hist = wh.read_clean(eng, day - timedelta(days=30), day)
        feats = build(hist)
        feats = feats[feats["day"] == day]
        n = wh.replace_day(
            eng, "features", day, feats, f"AND feature_version = '{FEATURE_VERSION}'"
        )
        print(f"build_features {day}: {n} rows, version {FEATURE_VERSION}")
        return n

    @task
    def quality_check(raw_rows: int, clean_rows: int, loaded: int, feature_rows: int) -> None:
        import yaml

        from tse_dzhynsa_bot import warehouse as wh

        cfg = yaml.safe_load((PROJECT / "configs" / "quality.yaml").read_text())
        day = batch_day()
        eng = wh.engine()
        channels = wh.count(
            eng, "SELECT count(DISTINCT channel) FROM posts_clean WHERE day=:d", d=day
        )
        ads = wh.count(eng, "SELECT coalesce(sum(label_ad),0) FROM posts_clean WHERE day=:d", d=day)
        errors = []
        if clean_rows < cfg["min_rows"]:
            errors.append(f"{clean_rows} clean rows < {cfg['min_rows']}")
        if channels < cfg["min_channels"]:
            errors.append(f"{channels} channels < {cfg['min_channels']}")
        empty_share = 1 - clean_rows / raw_rows if raw_rows else 1
        if empty_share > cfg["max_empty_text_share"]:
            errors.append(f"empty-text share {empty_share:.2f} > {cfg['max_empty_text_share']}")
        if clean_rows and ads / clean_rows > cfg["max_ad_share"]:
            errors.append(f"ad share {ads / clean_rows:.2f} > {cfg['max_ad_share']}")
        if not (clean_rows == loaded == feature_rows):
            errors.append(
                f"row counts differ: clean {clean_rows}, loaded {loaded}, features {feature_rows}"
            )
        print(
            f"quality_check {day}: raw={raw_rows} clean={clean_rows} channels={channels} ads={ads}"
        )
        if errors:
            raise ValueError("quality gate failed: " + "; ".join(errors))

    @task(retries=2, retry_delay=timedelta(minutes=1))
    def predict() -> None:
        """Score the day with the champion: POST to the scoring API (api service), which
        writes the `predictions` table. Runs only after quality_check passed."""
        import json
        import os
        import urllib.request

        url = os.environ.get("SCORING_URL", "http://api:8000") + "/predict-day"
        body = json.dumps({"day": batch_day().isoformat()}).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as resp:
            print(f"predict: {json.loads(resp.read())}")

    @task(retries=2, retry_delay=timedelta(minutes=2))
    def serve() -> None:
        """Lab 4: send every post of the day through the ML service on Minikube
        (POST /predict). The service logs each request, so the day's real posts become
        the drift job's current window. Skipped when ML_SERVICE_URL is not set (Lab 2
        stack without the cluster)."""
        import json
        import os
        import urllib.error
        import urllib.request
        from concurrent.futures import ThreadPoolExecutor

        import pandas as pd

        from tse_dzhynsa_bot import warehouse as wh

        base = os.environ.get("ML_SERVICE_URL", "")
        day = batch_day()
        if not base:
            print(f"serve {day}: skipped, ML_SERVICE_URL is not set")
            return
        raw = pd.read_parquet(staging(day, "raw"))
        clean = pd.read_parquet(staging(day, "clean"))[["channel", "id", "ts"]]
        rate = wh.read_features(wh.engine(), day)[["channel", "id", "channel_ad_rate_30d"]]
        rows = clean.merge(
            raw.drop_duplicates(["channel", "id"], keep="last"), on=["channel", "id"]
        ).merge(rate, on=["channel", "id"], how="left")

        def body(r) -> bytes:
            fwd = r.get("forward_from")
            links = r.get("links")
            return json.dumps(
                {
                    "text": r["text"],
                    "channel": r["channel"],
                    "id": int(r["id"]),
                    "ts": pd.Timestamp(r["ts"]).isoformat(),
                    "links": [str(u) for u in links] if links is not None else [],
                    "forward_from": None if fwd is None or pd.isna(fwd) else int(fwd),
                    "channel_ad_rate_30d": 0.0
                    if pd.isna(r["channel_ad_rate_30d"])
                    else float(r["channel_ad_rate_30d"]),
                },
                ensure_ascii=False,
            ).encode("utf-8")

        def send(r) -> str:
            req = urllib.request.Request(
                f"{base}/predict", body(r), {"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read())["verdict"]
            except (urllib.error.URLError, TimeoutError) as e:
                return f"error: {e}"

        with ThreadPoolExecutor(4) as pool:
            verdicts = list(pool.map(send, (r for _, r in rows.iterrows())))
        counts = pd.Series(verdicts).value_counts().to_dict()
        errors = sum(v for k, v in counts.items() if k.startswith("error"))
        print(f"serve {day}: {len(rows)} posts -> {base}/predict, verdicts {counts}")
        if rows.empty or errors > 0.05 * len(rows):
            raise RuntimeError(f"serve {day}: {errors} of {len(rows)} requests failed")

    @task
    def materialize() -> None:
        # Feast online store: the day's channel_stats (channel_ad_rate_30d) for serving
        from tse_dzhynsa_bot.feast_store import materialize as feast_materialize

        day = batch_day()
        feast_materialize(day, day)
        print(f"materialize {day}: channel_stats -> Feast online store")

    c = collect()
    raw = extract()
    v = validate()
    t = transform()
    ld = load()
    f = build_features()
    c >> raw >> v >> t >> ld >> f
    qc = quality_check(raw, t, ld, f)
    qc >> materialize() >> predict()
    qc >> serve()


ingest_daily()
