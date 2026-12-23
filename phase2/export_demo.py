"""Export sufficient catalog statistics for live semantic_10 scoring in FastAPI."""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare import CACHE, ROOT
from profiles import encode, metadata


def export(source, meta, output):
    data = np.load(source)
    t = data["t"]
    keep = data["r"]>=4
    scores = np.bincount(data["i"][keep], np.exp2((t[keep]-t.max())/86400000/10),
                         minlength=len(data["items"]))
    order = np.argsort(-scores,kind="stable")
    # Three prior items can be excluded. The largest possible multiplier is 3.
    ids = order[scores[order] >= scores[order[12]]/3]
    keys = data["items"][ids]
    if meta:
        docs,_,_ = metadata(meta,keys)
        fields = "full metadata"
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(ROOT/"data/processed/Electronics_sample_items.parquet",
                             filters=[("parent_asin","in",keys.tolist())]).to_pylist()
        by_id = {r["parent_asin"]:r for r in rows}
        docs = [" ".join([by_id[k]["title"],*(by_id[k]["categories"] or [])]) for k in keys]
        fields = "titles and categories"
    assert all(docs)
    vectors = encode(docs,"semantic","cpu")
    fixture = dict(model="semantic_10",fields=fields,trend_days=10,profile_days=730,
                   strength=2,threshold=.5,limit=3,items=[
        dict(item=str(key),title=doc[:160],trend=float(scores[idx]),
             vector=np.round(v.astype(float),7).tolist())
        for idx,key,doc,v in zip(ids,keys,docs,vectors)])
    output.write_text(json.dumps(fixture,separators=(",",":")),encoding="utf8")
    print("Exported",len(keys),"candidates using",fields)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--meta",type=Path)
    p.add_argument("--output",type=Path,default=ROOT/"demo/picks.json")
    args = p.parse_args()
    export(CACHE/"validation.npz",args.meta,args.output)
