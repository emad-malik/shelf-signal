"""Show the settings and held-out comparisons from a single E-G run."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
print("Config order: popularity days, preference days, strength, threshold")
print(json.loads((root/"locked.json").read_text())["configs"])
print("Earlier-window fit",json.loads((root/"fit.json").read_text()))
for label in ("confirm","remaining"):
    if not (root/f"{label}.json").exists():
        continue
    report = json.loads((root/f"{label}.json").read_text())
    print(f"\n{label}  users={report['users']}  mean pool={report['mean_pool']:.1f}  "
          f"union recall={report['union_recall']:.3%}")
    print("model              NDCG10    hit10  recall10 recall100 recall500   NDCG gain vs tuned popularity (95% CI)")
    for name,m in report["models"].items():
        delta = m["vs_tuned"]
        lo,hi = delta["ci95"]
        print(f"{name:16} {m['ndcg10']:9.6f} {m['hit10']:8.3%} {m['recall10']:8.3%} "
              f"{m['recall100']:9.3%} {m['recall500']:9.3%} "
              f"{delta['gain']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
    print("Tuned semantic vs same popularity half-life",report["models"]["tuned_semantic"]["vs_matched"])
