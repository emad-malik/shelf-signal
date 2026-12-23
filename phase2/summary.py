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
