"""Move a registry alias to another version (Lab 4: promotion is a registry operation).

    uv run python scripts/promote.py --version 2            # dzhynsa-tfidf@champion -> v2
    kubectl -n dzhynsa rollout restart deployment/ml        # or wait <= 60 s for the reload
    curl http://localhost:8000/health                        # "model": "dzhynsa-tfidf/2"

MLFLOW_TRACKING_URI points at the in-cluster server through a port-forward
(scripts/up.ps1 prints it).
"""

import argparse

from mlflow import MlflowClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dzhynsa-tfidf")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--version", required=True)
    args = ap.parse_args()
    c = MlflowClient()
    try:
        old = c.get_model_version_by_alias(args.name, args.alias).version
    except Exception:
        old = None
    c.set_registered_model_alias(args.name, args.alias, args.version)
    print(f"{args.name}@{args.alias}: v{old} -> v{args.version}")


if __name__ == "__main__":
    main()
