"""Candidates for the hand-labelled "джинса" seed set (unmarked paid posts).

Nobody can read 85k posts, so this script pulls ~300 likely candidates from four sources
into one CSV; a person opens each link and fills `label` (yes / no / unsure):

- copy_of_marked: an unmarked post whose text is almost the same (e5 cosine >= --min-sim,
  within --days days) as a post that some channel DID mark as an ad. The strongest signal:
  the same paid text was placed in several channels and only some of them marked it;
- tfidf: unmarked posts with the highest P(ad) from the registered TF-IDF champion;
- llm: posts the LLM zero-shot run called an ad although the channel did not mark them
  (.repro/llm_zero_shot_predictions.csv, if that run exists);
- signals: unmarked posts with a promo code, a phone number or an invite link (random sample);
- entity: unmarked posts that name a brand / service / channel from --entities
  (configs/dzhynsa_entities.yaml): every keyword match (any alias, case-insensitive) plus
  the nearest posts by meaning from the pgvector index (e5 search for "реклама <name>").

    uv run --env-file .env python -m tse_dzhynsa_bot.mine_dzhynsa
    uv run --env-file .env python -m tse_dzhynsa_bot.mine_dzhynsa --out data/gold/x.csv \
        --entities configs/dzhynsa_entities.yaml --only-entities   # entities only
    -> data/gold/dzhynsa_candidates.csv (open in Excel; keep the file name when labelled)

What counts as "yes" (джинса): the post promotes a product, service, shop, app, channel,
event or person for the benefit of a third party, and the channel did not mark it as an ad.
"unsure": looks paid but could be the channel's own news or opinion (most political PR).
The labelled posts are TEST data only: never train on them.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml
from sqlalchemy import text

from tse_dzhynsa_bot import rag
from tse_dzhynsa_bot.features import FEATURE_VERSION

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "gold" / "dzhynsa_candidates.csv"
PRIORITY = ["copy_of_marked", "entity", "llm", "tfidf", "signals"]


def read_features(eng, start, end) -> pd.DataFrame:
    q = text(
        "SELECT * FROM features WHERE feature_version = :v "
        "AND day >= :s AND (CAST(:e AS date) IS NULL OR day <= :e)"
    )
    return pd.read_sql(q, eng, params={"v": FEATURE_VERSION, "s": start, "e": end})


def copies_of_marked(eng, version: str, min_sim: float, days: int) -> pd.DataFrame:
    """Unmarked chunks near-identical to a marked chunk (pgvector, exact)."""
    q = text(
        """
        WITH marked AS (
            SELECT c.* FROM rag_chunks c
            JOIN features f ON f.channel = c.channel AND f.id = c.post_id
             AND f.feature_version = :fv AND f.label_ad = 1
            WHERE c.index_version = :v
        )
        SELECT u.channel, u.post_id AS id, m.channel AS src_channel, m.post_id AS src_id,
               1 - (u.embedding <=> m.embedding) AS sim
        FROM marked m
        JOIN rag_chunks u ON u.index_version = :v
         AND abs(u.day - m.day) <= :days
         AND NOT (u.channel = m.channel AND u.post_id = m.post_id)
        JOIN features f ON f.channel = u.channel AND f.id = u.post_id
         AND f.feature_version = :fv AND f.label_ad = 0
        WHERE (u.embedding <=> m.embedding) <= :maxdist
        """
    )
    params = {"v": version, "fv": FEATURE_VERSION, "days": days, "maxdist": 1 - min_sim}
    df = pd.read_sql(q, eng, params=params)
    if df.empty:
        return df
    df = df.sort_values("sim", ascending=False).drop_duplicates(["channel", "id"])
    df["copy_of"] = df["src_channel"] + ":" + df["src_id"].astype(str)
    return df[["channel", "id", "copy_of", "sim"]]


def tfidf_scores(unmarked: pd.DataFrame) -> pd.Series | None:
    try:
        import mlflow

        model = mlflow.sklearn.load_model("models:/dzhynsa-tfidf@champion")
        return pd.Series(model.predict_proba(unmarked)[:, 1], index=unmarked.index)
    except Exception as e:  # registry down: the other sources still work
        print(f"TF-IDF scores skipped: {e}")
        return None


def llm_positives() -> pd.DataFrame:
    path = ROOT / ".repro" / "llm_zero_shot_predictions.csv"
    if not path.exists():
        return pd.DataFrame(columns=["channel", "id", "llm_reason"])
    p = pd.read_csv(path)
    p = p[(p["label_ad"] == 0) & (p["is_ad"] == 1)]
    return p.rename(columns={"reason": "llm_reason"})[["channel", "id", "llm_reason"]]


def load_entities(path: Path) -> list[dict]:
    """[{name, aliases}] from YAML; a bare string is a name with no aliases."""
    items = yaml.safe_load(path.read_text(encoding="utf-8"))["entities"]
    out = []
    for it in items:
        it = {"name": it} if isinstance(it, str) else it
        out.append(
            {
                "name": it["name"],
                "aliases": [it["name"], *it.get("aliases", [])],
                "exact": bool(it.get("exact", False)),  # whole word only (short names: ГУР)
                "exclude_channels": set(it.get("exclude_channels", [])),  # own channel
            }
        )
    return out


def entity_matches(unmarked: pd.DataFrame, entities: list[dict], per_entity: int) -> pd.DataFrame:
    """Keyword hits: an alias at the start of a word (a stem: "Кличк" finds "Кличка"), or the
    whole word with `exact: true`; case-insensitive. A random sample of per_entity hits, so
    a name that is in every news post does not fill the file with the oldest ones."""
    body = unmarked["text_clean"].fillna("")
    rows = []
    for e in entities:
        tail = r"(?!\w)" if e.get("exact") else ""
        pattern = "|".join(r"(?<!\w)" + re.escape(a) + tail for a in e["aliases"])
        hit = body.str.contains(pattern, case=False, regex=True)
        hit &= ~unmarked["channel"].isin(e.get("exclude_channels", set()))
        sub = unmarked[hit]
        sub = sub.sample(min(per_entity, len(sub)), random_state=0)
        rows.append(sub[["channel", "id"]].assign(entity=e["name"], match="keyword"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def entity_semantic(eng, cfg: dict, entities: list[dict], k: int, unmarked_keys: set):
    """Nearest chunks by meaning (pgvector) for "реклама <name>", unmarked posts only."""
    embedder, version, rows = rag.Embedder(cfg), rag.index_version(cfg), []
    for e in entities:
        for h in rag.search(eng, embedder, f"реклама {e['name']}", k * 3, version):
            own = h["channel"] in e.get("exclude_channels", set())
            if (h["channel"], h["post_id"]) in unmarked_keys and not own:
                rows.append(
                    {
                        "channel": h["channel"],
                        "id": h["post_id"],
                        "entity": e["name"],
                        "match": f"semantic {h['score']:.2f}",
                    }
                )
        rows_e = [r for r in rows if r["entity"] == e["name"]]
        rows = [r for r in rows if r["entity"] != e["name"]] + rows_e[:k]
    return pd.DataFrame(rows, columns=["channel", "id", "entity", "match"])


def other_sources(args, eng, version, unmarked, parts):
    cp = copies_of_marked(eng, version, args.min_sim, args.days).head(args.max_copies)
    parts.append(cp[["channel", "id"]].assign(source="copy_of_marked"))
    print(f"copy_of_marked: {len(cp)} (index {version})")

    p = tfidf_scores(unmarked)
    if p is not None:
        unmarked["p_tfidf"] = p
        top = unmarked.nlargest(args.n_tfidf, "p_tfidf")[["channel", "id"]]
        parts.append(top.assign(source="tfidf"))
        print(f"tfidf: {len(top)} (P(ad) >= {unmarked.loc[top.index, 'p_tfidf'].min():.2f})")

    lp = llm_positives()
    parts.append(lp[["channel", "id"]].assign(source="llm"))
    print(f"llm: {len(lp)}")

    sig = unmarked[
        (unmarked["has_promo_code"] == 1)
        | (unmarked["has_phone"] == 1)
        | (unmarked["has_invite_link"] == 1)
    ]
    sig = sig.sample(min(args.n_signals, len(sig)), random_state=args.seed)
    parts.append(sig[["channel", "id"]].assign(source="signals"))
    print(f"signals: {len(sig)}")

    return parts, cp, lp


def main() -> None:
    from tse_dzhynsa_bot.warehouse import engine

    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-01", help="first day (test months only)")
    ap.add_argument("--end", default=None, help="last day (default: last loaded)")
    ap.add_argument("--config", type=Path, default=rag.DEFAULT_CONFIG, help="index for copies")
    ap.add_argument("--min-sim", type=float, default=0.92)
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--n-tfidf", type=int, default=150)
    ap.add_argument("--n-signals", type=int, default=50)
    ap.add_argument("--max-copies", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--entities", type=Path, help="YAML list of brands/services/channels")
    ap.add_argument("--per-entity", type=int, default=30, help="keyword hits per entity")
    ap.add_argument("--semantic-k", type=int, default=10, help="pgvector hits per entity, 0=off")
    ap.add_argument("--only-entities", action="store_true", help="skip the other sources")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    eng = engine()
    feats = read_features(eng, args.start, args.end)
    unmarked = feats[feats["label_ad"] == 0].reset_index(drop=True)
    print(f"{len(feats)} posts, {len(unmarked)} unmarked, {int(feats['label_ad'].sum())} marked")

    parts, cp, lp = [], pd.DataFrame(), pd.DataFrame(columns=["channel", "id", "llm_reason"])
    cfg = rag.load_config(args.config)
    version = rag.index_version(cfg)
    ents = pd.DataFrame()
    if args.entities:
        entities = load_entities(args.entities)
        ents = entity_matches(unmarked, entities, args.per_entity)
        if args.semantic_k:
            keys = set(zip(unmarked["channel"], unmarked["id"], strict=True))
            ents = pd.concat([ents, entity_semantic(eng, cfg, entities, args.semantic_k, keys)])
        ents = ents.drop_duplicates(["channel", "id"])
        parts.append(ents[["channel", "id"]].assign(source="entity"))
        print(f"entity: {len(ents)} ({len(entities)} entities)")
        print(ents.groupby("entity").size().to_string())
    if not args.only_entities:
        parts, cp, lp = other_sources(args, eng, version, unmarked, parts)
    if not parts:
        raise SystemExit("no sources: pass --entities or drop --only-entities")
    cand = pd.concat(parts, ignore_index=True)
    cand["rank"] = cand["source"].map(PRIORITY.index)
    sources = cand.groupby(["channel", "id"])["source"].agg(lambda s: " ".join(sorted(set(s))))
    cand = cand.sort_values("rank").drop_duplicates(["channel", "id"]).drop(columns="source")
    cand = cand.merge(sources.rename("source").reset_index(), on=["channel", "id"])
    cols = ["channel", "id", "day", "text_clean", "link_domains"]
    cols += ["p_tfidf"] if "p_tfidf" in unmarked else []
    cand = cand.merge(unmarked[cols], on=["channel", "id"])  # drops rows outside the period
    if len(cp):
        cand = cand.merge(cp[["channel", "id", "copy_of", "sim"]], on=["channel", "id"], how="left")
    cand = cand.merge(lp, on=["channel", "id"], how="left")
    if len(ents):
        first = {"entity": ("entity", "first"), "match": ("match", "first")}
        e = ents.groupby(["channel", "id"]).agg(**first)
        cand = cand.merge(e.reset_index(), on=["channel", "id"], how="left")
    cand["link"] = "https://t.me/" + cand["channel"] + "/" + cand["id"].astype(str)
    cand["text"] = cand["text_clean"].fillna("").str.slice(0, 700)
    cand["label"] = ""  # yes / no / unsure
    cand["note"] = ""
    order = ["label", "note", "link", "source", "day", "text", "copy_of", "sim", "p_tfidf"]
    order += ["entity", "match", "llm_reason", "link_domains", "channel", "id"]
    cand = cand.sort_values(["rank", "day"]).reindex(columns=order)
    if "sim" in cand:
        cand["sim"] = cand["sim"].round(3)
    if "p_tfidf" in cand:
        cand["p_tfidf"] = cand["p_tfidf"].astype(float).round(3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: labels would be lost. Use --out for a new file.")
    cand.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"{len(cand)} candidates -> {args.out}")
    print(cand["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
