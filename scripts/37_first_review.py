"""Build a guest-to-first-review replay and audit the one-review subset.

Use only history for the example. Later positives enter the separate audit below.
"""
import json

import numpy as np
import polars as pl

import usercf as cf

exp = cf.load_script("35_segment_experiments")
WINDOW = "train_valid"
EARBUDS = 171374  # TOZO T6 in the frozen item registry


def build():
    folder = cf.window_dir(WINDOW)
    w = cf.load_window(WINDOW)
    h = pl.read_parquet(folder / "history_interactions.parquet")
    labels = pl.read_parquet(folder / "user_clusters/dec_k10__s0.parquet").sort("user_idx")
    assert np.array_equal(labels["user_idx"].to_numpy(), np.arange(w.n_users))
    dec = labels["label"].to_numpy()
    same = h.filter((pl.col("item_idx") == EARBUDS) & (pl.col("rating") == 5))["user_idx"].to_numpy()
    same = same[w.n_hist[same] == 1]
    assert len(same) and len(np.unique(dec[same])) == 1
    group = int(dec[same[0]])
    pool = w.pop_order
    short = np.flatnonzero(w.n_hist == 1)
    grouped = np.full((len(short), 10), -1, dtype=np.int32)
    no_neighbor = np.full(len(short), -1)
    for g, overall, local in exp.preference(h, dec, w.n_items):
        score = .75 * overall + .25 * local
        order = pool[np.argsort(-score[pool], kind="stable")]
        idx = np.flatnonzero(dec[short] == g)
        grouped[idx] = exp.rank(w, short[idx], order, no_neighbor[idx])
        if g == group:
            example_scores = score
            example_local = local
    trends = pool[np.argsort(-overall[pool], kind="stable")]
    plain = exp.rank(w, short, trends, no_neighbor)
    assert np.all(grouped >= 0)
    for rows in [plain, grouped]:
        assert not w.B[short[:, None], rows].count_nonzero()
        assert np.all(np.diff(np.sort(rows), axis=1) > 0)
    matching = np.searchsorted(short, same)
    assert np.all(grouped[matching] == grouped[matching[0]])
    guest = dict(start=trends[:10].tolist(), after=grouped[matching[0]].tolist(),
                 recent=plain[matching[0]].tolist(), reviewed=EARBUDS)
    path = cf.ROOT/"data/processed/dec_demo.json"
    bundle = json.loads(path.read_text(encoding="utf8"))
    assert "TOZO T6" in bundle["titles"][str(EARBUDS)]
    for key in ("start","after","recent"):
        assert all(str(i) in bundle["titles"] for i in guest[key])
    bundle["guest"] = guest
    path.write_text(json.dumps(bundle, indent=2), encoding="utf8")
    details = dict(cluster=group, cluster_users=int((dec==group).sum()),
                   identical_profiles=len(same), smoothed_rating=(5+5*h["rating"].mean())/6,
                   shares={str(i):dict(global_share=overall[i], group_share=example_local[i],
                                       score=example_scores[i]) for i in guest["after"]})

    # The subset contains exactly one earlier review and at least one later positive.
    pos, _ = cf.load_targets(WINDOW)
    valid = np.flatnonzero(np.isin(short, list(pos)))
    report = {"example":details,"one_review_evaluated":len(valid)}
    hits = []
    for key, recs in [("trends", plain), ("with_group", grouped)]:
        matched = [len(set(recs[j]) & pos[short[j]]) for j in valid]
        recall = np.array([m/len(pos[short[j]]) for m,j in zip(matched,valid)])
        report[key] = dict(hit_users=int(np.count_nonzero(matched)),recall=recall.mean())
        hits.append(recall)
    report["paired_recall"] = cf.paired_bootstrap(hits[1], hits[0])
    (exp.OUT/"first_review.json").write_text(json.dumps(report,indent=2))
    print(guest, report["one_review_evaluated"], report["trends"], report["with_group"],
          report["paired_recall"])


if __name__ == "__main__":
    build()
