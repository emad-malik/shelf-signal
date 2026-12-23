"""Print compact ranking and retrieval results from one run."""
import json
from pathlib import Path
import sys

print("model        users    NDCG10     hit10  recall10 recall100 recall500   gain vs recent (95% CI)")
for path in sorted(Path(sys.argv[1]).glob("*.json")):
    d = json.loads(path.read_text())
    m = d["metrics"]["all"]
    delta = d["paired_ndcg10_vs_recent"]
    lo,hi = delta["ci95"]
    print(f"{d['model']:11} {m['users']:6} {m['ndcg10']:9.6f} {m['hit10']:9.3%} "
          f"{m['recall10']:9.3%} {m['recall100']:9.3%} {m['recall500']:9.3%} "
          f"{delta['gain']:+.6f} [{lo:+.6f}, {hi:+.6f}]")

print("\nmodel       union recall  new users*  fixed 500  gained/lost pairs  fixed recall gain (95% CI)")
for path in sorted(Path(sys.argv[1]).glob("*.json")):
    d = json.loads(path.read_text())
    c = d.get("complement")
    if not c:
        continue
    delta = c["paired_change"]
    lo,hi = delta["ci95"]
    print(f"{d['model']:11} {c['union_recall']:10.3%} {c['users_with_new_hits']:10} "
          f"{c['fixed_recall']:11.3%} {c['gained_pairs']:8}/{c['lost_pairs']:<8} "
          f"{delta['gain']:+.3%} [{lo:+.3%}, {hi:+.3%}]")
print("* Shoppers with any extra match outside the recent top 500.")

for path in sorted(Path(sys.argv[1]).glob("als_*d.json")):
    d = json.loads(path.read_text())
    delta = d.get("paired_ndcg10_vs_als")
    if delta:
        lo,hi = delta["ci95"]
        print(f"{d['model']} vs plain ALS, NDCG gain {delta['gain']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
if (Path(sys.argv[1])/"weighted.json").exists():
    d = json.loads((Path(sys.argv[1])/"weighted.json").read_text())
    print("Metadata coverage (product counts)",d["data"].get("metadata"))
    print("All-source pool",d["pool"])
