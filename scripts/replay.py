"""Replay held-out posts through the deployed ML service (Lab 4, drift injection).

    kubectl -n dzhynsa port-forward svc/ml 8081:8000      # in another terminal
    uv run python scripts/replay.py --n 300                         # clean baseline window
    uv run python scripts/replay.py --n 300 --shift-frac 0.3 --seed 1   # shifted window

Rows: posts of the test month (October, never trained on) from data/raw (`dvc pull`),
with the same features as training (channel_ad_rate_30d over the previous 30 days).
Every row goes to POST /predict, so the service's own request log becomes the current
window; nothing is written to that log by hand.

The shift (--shift-frac of the rows, chosen at random): a hidden-promo block is
appended to the post text: a discount with a promo code, a shop link and a Telegram
invite link ("new vocabulary"). It raises n_links by 2 and sets has_promo_code and
has_invite_link on those rows; the shift is written to .repro/replay_<time>.json.
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from tse_dzhynsa_bot.features import build_features, clean, read_raw_range

ROOT = Path(__file__).resolve().parents[1]
PROMO = (
    "\n\n🔥 Тільки сьогодні знижка 30% за промокодом KYIV30 👉 https://shop.example.ua/promo"
    "\nПідписуйтесь на канал партнера: https://t.me/+PartnerPromo"
)


def load_rows(start: date, end: date, history_from: date):
    raw = read_raw_range(ROOT / "data" / "raw", history_from, end)
    rows = clean(raw)
    rows["channel_ad_rate_30d"] = build_features(rows)["channel_ad_rate_30d"].to_numpy()
    rows = rows.merge(
        raw[["channel", "id", "text"]].drop_duplicates(["channel", "id"]),
        on=["channel", "id"],
        how="left",
    )
    return rows[(rows["day"] >= start) & (rows["day"] <= end)].reset_index(drop=True)


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url,
        json.dumps(body, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8081")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--start", type=date.fromisoformat, default=date(2026, 10, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 10, 27))
    ap.add_argument("--shift-frac", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.01, help="seconds between requests")
    args = ap.parse_args()

    rows = load_rows(args.start, args.end, date(2026, 9, 1))
    rng = np.random.default_rng(args.seed)
    sample = rows.iloc[rng.choice(len(rows), size=min(args.n, len(rows)), replace=False)]
    shifted = set(
        rng.choice(
            len(sample), size=int(round(args.shift_frac * len(sample))), replace=False
        ).tolist()
    )
    verdicts, errors, t0 = Counter(), 0, time.perf_counter()
    for i, r in enumerate(sample.itertuples(index=False)):
        body = {
            "text": (r.text or r.text_clean) + (PROMO if i in shifted else ""),
            "channel": r.channel,
            "id": int(r.id),
            "ts": r.ts.isoformat(),
            "links": list(r.links),
            "forward_from": None
            if r.forward_from is None or r.forward_from != r.forward_from
            else int(r.forward_from),
            "channel_ad_rate_30d": float(r.channel_ad_rate_30d),
        }
        try:
            verdicts[post(f"{args.url}/predict", body)["verdict"]] += 1
        except (urllib.error.URLError, TimeoutError) as e:
            errors += 1
            print(f"request {i} failed: {e}")
        time.sleep(args.sleep)
    summary = {
        "sent_at": datetime.now(UTC).isoformat(),
        "rows": len(sample),
        "period": f"{args.start}..{args.end}",
        "shift": "hidden-promo block appended to text (+2 links, promo code, invite link)"
        if shifted
        else "none",
        "shift_frac": args.shift_frac,
        "shifted_rows": len(shifted),
        "seed": args.seed,
        "verdicts": dict(verdicts),
        "errors": errors,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    out = ROOT / ".repro" / f"replay_{datetime.now(UTC):%Y%m%dT%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
