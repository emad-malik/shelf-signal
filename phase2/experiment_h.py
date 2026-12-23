"""Focused temporal personalization. No graph retraining or test-split access."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from efg import metrics, save, semantic_lists
from prepare import CACHE
from run import compare
from tuning import History, panels, tune, vectors


DAYS = (7, 10, 14, 21)
PREVIOUS = (7, 365, 2, .4)
METRICS = ("ndcg10", "hit10", "recall10", "recall100", "recall500")


def grid():
    return list(product(DAYS, (180, 365, 730), (.5, 1, 1.5, 2, 2.5, 3), (.3, .4, .5, .6)))


def best_per_day(ordered, count):
    return [c for d in DAYS for c in [v for v in ordered if v[0] == d and v[2] > 0][:count]]


def split(vu, sizes=(5000, 20000, 50000, 5000)):
    # Reuse E's two tuning panels, skip G's confirmation panel entirely.
    first, second, _, check, _ = panels(vu, sizes)
    return first, second, check


def choose(h, vec, first, second, out):
    controls = [(d, 0, 0, 0) for d in DAYS]
    rows = tune(h, first, vec, controls + grid(), out / "screen.json")
    shortlist = best_per_day(rows, 5)
    if PREVIOUS not in shortlist:
        shortlist.append(PREVIOUS)
    rows = tune(h, second, vec, controls + shortlist, out / "selection.json")
    configs = {"previous": PREVIOUS}
    for d, half, strength, threshold in best_per_day(rows, 1):
        configs[f"pop_{d}"] = (d, 0, 0, 0)
        configs[f"semantic_{d}"] = (d, half, strength, threshold)
    return configs


def assess(h, vec, users, configs, device):
    orders = {d: h.order(d) for d in DAYS}
    gpu = torch.tensor(vec, device=device)
    values = {name: [] for name in configs}
    for start in range(0, len(users), 32):
        ids = users[start:start+32]
        truth = h.targets(ids)
        ranked = semantic_lists(h, ids, gpu, vec, configs, orders)
        for name, picks in ranked.items():
            assert not h.seen[ids[:, None], picks].count_nonzero()
            assert not (np.diff(np.sort(picks, axis=1), axis=1) == 0).any()
            values[name].append(metrics(picks, truth))
        if start % 1024 == 0:
            print("Compared", min(start+32, len(users)), "of", len(users), flush=True)
    arrays = {name: np.concatenate(parts) for name, parts in values.items()}
    results = {}
    for name, a in arrays.items():
        control = f"pop_{configs[name][0]}"
        results[name] = dict(metrics=dict(zip(METRICS, a.mean(axis=0).tolist())),
                             vs_matched=compare(a[:, 0]-arrays[control][:, 0]),
                             vs_14d=compare(a[:, 0]-arrays["pop_14"][:, 0]))
    return results


def interval(delta):
    lo, hi = delta["ci95"]
    return f"{delta['gain']:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def summary(report):
    lines = [f"Experiment H | {report['comparison_users']} shoppers | Primary comparison: 14 days",
             "Settings: trend days, profile days, strength, cosine threshold",
             "model         NDCG10   hit10  recall10 recall100 recall500  settings"]
    for name, row in report["results"].items():
        m = row["metrics"]
        lines.append(f"{name:12} {m['ndcg10']:.6f} {m['hit10']:7.3%} {m['recall10']:8.3%} "
                     f"{m['recall100']:9.3%} {m['recall500']:9.3%}  {report['configs'][name]}")
    lines.append("Paired NDCG@10 gain (95% CI)     vs matched popularity             vs 14-day popularity")
    for name, row in report["results"].items():
        if not name.startswith("pop_"):
            lines.append(f"{name:12} {interval(row['vs_matched'])}    {interval(row['vs_14d'])}")
    return "\n".join(lines)


def run(data_path, meta, out, device, sizes=(5000, 20000, 50000, 5000)):
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    cache = data_path.parent / "embeddings"
    cache.mkdir(exist_ok=True)
    data = np.load(data_path)
    first, second, check = split(data["vu"], sizes)
    h = History(data)
    assert np.array_equal(h.ids, np.arange(len(data["items"])))
    vec = vectors(meta, data["items"], cache, device)[-1]
    print("Screening 288 personalized settings and four controls", flush=True)
    configs = choose(h, vec, first, second, out)
    save(out / "locked.json", configs)
    results = assess(h, vec, check, configs, device)
    report = dict(configs=configs, results=results, comparison_users=len(check),
                  panel_sizes=sizes, seed=42, history_end_ms=h.end, primary="semantic_14")
    save(out / "comparison.json", report)
    text = summary(report)
    (out / "summary.txt").write_text(text+"\n")
    print(text)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--data", type=Path, default=CACHE / "validation.npz")
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.meta, args.out, args.device)
