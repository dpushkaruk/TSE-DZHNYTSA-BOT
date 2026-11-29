"""Copy runs and registered models from a local MLflow store (mlflow.db) to a server.

Runs made without MLFLOW_TRACKING_URI land in ./mlflow.db; this moves them to the
docker-compose server (or the in-cluster one) without re-running anything.

    uv run python scripts/migrate_mlflow.py --dst http://localhost:5000

Per run: params, full metric history, tags, artifacts; the copy is tagged
`migrated_from=<source run id>`, so a second call skips what is already there.
Registered versions are re-logged from the source model into the copied run, registered
under the same name with the same tags, and get the same aliases (the previous holder
of an alias is printed).
"""

import argparse
import sys
import tempfile

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric, Param

SKIP_TAGS = ("mlflow.log-model.history",)


def copy_run(src: MlflowClient, dst: MlflowClient, run, exp_id: str) -> str:
    done = dst.search_runs([exp_id], f"tags.migrated_from = '{run.info.run_id}'")
    if done:  # copied before; finish it if an earlier call stopped half-way
        if done[0].info.status != run.info.status:
            dst.set_terminated(done[0].info.run_id, run.info.status, run.info.end_time)
        return done[0].info.run_id
    tags = {k: v for k, v in run.data.tags.items() if k not in SKIP_TAGS}
    tags["migrated_from"] = run.info.run_id
    new = dst.create_run(
        exp_id, start_time=run.info.start_time, tags=tags, run_name=run.info.run_name
    )
    rid = new.info.run_id
    params = [Param(k, v) for k, v in run.data.params.items()]
    metrics = [
        Metric(m.key, m.value, m.timestamp, m.step)
        for key in run.data.metrics
        for m in src.get_metric_history(run.info.run_id, key)
    ]
    for i in range(0, max(len(params), len(metrics), 1), 100):
        dst.log_batch(rid, metrics=metrics[i : i + 100], params=params[i : i + 100])
    with tempfile.TemporaryDirectory() as tmp:
        if src.list_artifacts(run.info.run_id):
            dst.log_artifacts(rid, src.download_artifacts(run.info.run_id, "", tmp))
    dst.set_terminated(rid, run.info.status, run.info.end_time)
    return rid


def copy_models(src_uri: str, dst_uri: str, run_map: dict[str, str]) -> None:
    src, dst = MlflowClient(src_uri), MlflowClient(dst_uri)
    for rm in src.search_registered_models():
        aliases: dict[str, list[str]] = {}
        for a, v in (rm.aliases or {}).items():
            aliases.setdefault(str(v), []).append(a)
        for mv in src.search_model_versions(f"name = '{rm.name}'"):
            new_run = run_map.get(mv.run_id)
            if new_run is None:
                print(f"skip {rm.name} v{mv.version}: its run was not copied")
                continue
            have = [
                v
                for v in dst.search_model_versions(f"name = '{rm.name}'")
                if v.tags.get("migrated_from_version") == str(mv.version) and v.run_id == new_run
            ]
            if have:
                new_v = have[0].version
            else:
                mlflow.set_tracking_uri(src_uri)
                model = mlflow.sklearn.load_model(f"models:/{rm.name}/{mv.version}")
                mlflow.set_tracking_uri(dst_uri)
                with mlflow.start_run(run_id=new_run):
                    info = mlflow.sklearn.log_model(
                        model, name="model", serialization_format="cloudpickle"
                    )
                new_v = mlflow.register_model(info.model_uri, rm.name).version
                for k, v in mv.tags.items():
                    dst.set_model_version_tag(rm.name, new_v, k, v)
                dst.set_model_version_tag(rm.name, new_v, "migrated_from_version", str(mv.version))
            for a in aliases.get(str(mv.version), []):
                try:
                    old = dst.get_model_version_by_alias(rm.name, a).version
                except Exception:
                    old = None
                dst.set_registered_model_alias(rm.name, a, new_v)
                print(f"{rm.name} v{mv.version} -> v{new_v} @{a} (was v{old})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # MLflow prints emoji (cp1251)
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="sqlite:///mlflow.db")
    ap.add_argument("--dst", default="http://localhost:5000")
    args = ap.parse_args()
    src, dst = MlflowClient(args.src), MlflowClient(args.dst)
    run_map = {}
    for exp in src.search_experiments():
        runs = src.search_runs([exp.experiment_id], max_results=5000)
        if not runs:
            continue
        d = dst.get_experiment_by_name(exp.name)
        exp_id = d.experiment_id if d else dst.create_experiment(exp.name)
        for run in runs:
            run_map[run.info.run_id] = copy_run(src, dst, run, exp_id)
        print(f"{exp.name}: {len(runs)} runs")
    copy_models(args.src, args.dst, run_map)


if __name__ == "__main__":
    main()
