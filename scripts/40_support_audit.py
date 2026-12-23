"""Hold shoppers fixed and change the historical supporting population. No tuning."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
import usercf as cf

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"data/processed/phase1"
OUT = ROOT/"results/diagnostics"
NITEMS = 368228
DISCOUNT = 1/np.log2(np.arange(2,12))


def scan(name):
    for batch in pq.ParquetFile(CACHE/f"{name}.parquet").iter_batches(131072):
        yield tuple(c.to_numpy() for c in batch.columns)


def arm_masks(sample, n, later, panel):
    eligible = (n>0)&(later>0)
    arms = {"sample":sample,"eligible":eligible,"full":np.ones(len(sample),bool)}
    fixed = np.zeros(len(n),bool)
    fixed[panel] = True
    budget = n[sample].sum()-n[panel].sum()
    for seed in (7,42,91):
        for group, pool in [("returning",eligible), ("history",n>0)]:
            order = np.random.default_rng(seed).permutation(np.flatnonzero(pool & ~fixed))
            for basis,limit in [("users",sample.sum()-len(panel)),
                                ("rows",np.searchsorted(n[order].cumsum(),budget,side="right"))]:
                mask = fixed.copy()
                mask[order[:limit]] = True
                arms[f"{group}_{basis}_{seed}"] = mask
    return arms


def support(users, arms, matrix, truth):
    # All arms keep complete reviewer histories. Intersect each eligible neighbor
    # set with the arm membership instead of recomputing overlaps for every draw.
    out = {k:np.zeros(len(users),int) for k in arms}
    # Same unrestricted CF recipe as usercf.run. Work only on the rows with
    # two shared items to avoid materializing several full float matrices.
    orders = {}
    for key,mask in arms.items():
        sub = matrix[mask]
        freq = np.bincount(sub.indices[sub.data>=4],minlength=matrix.shape[1])
        order = np.argsort(-freq,kind="stable")
        orders[key] = order,np.argsort(order)
        del sub
    scores = {k:np.zeros(len(users)) for k in arms}
    inverted = matrix.T.tocsr()
    for j,u in enumerate(users):
        seen = matrix.indices[matrix.indptr[u]:matrix.indptr[u+1]]
        ids,count = np.unique(inverted[seen].indices,return_counts=True) if len(seen)>=2 else (np.array([],int),np.array([],int))
        shared = (count>=2)&(ids!=u)
        possible = ids[shared]
        if len(possible):
            sub = matrix[possible].astype(float)
            good = (sub.data>=4)&~np.isin(sub.indices,seen)
            usable = np.add.reduceat(good,sub.indptr[:-1])>0
            row = matrix[u].astype(float)
            norm = np.sqrt(np.add.reduceat(sub.data**2,sub.indptr[:-1]))
            overlap = count[shared]
            sim = (sub[:,seen] @ row.data)/(norm*np.linalg.norm(row.data))*overlap/(overlap+cf.SIM_SHRINK)
        for key,mask in arms.items():
            order,rank = orders[key]
            picks = []
            if len(possible):
                keep = usable & mask[possible]
                out[key][j] = keep.sum()
                top = cf.top_neighbors(possible,sim,keep,50)
                if len(top):
                    rows = sub[top]
                    pos = rows.data>=4
                    items,inv = np.unique(rows.indices[pos],return_inverse=True)
                    weights = np.repeat(sim[top],np.diff(rows.indptr))[pos]
                    picks = cf.rank_items(items,np.bincount(inv,weights),seen,rank,10).tolist()
            if len(picks)<10:
                picks.extend(cf.recommend_popular(order,set(seen)|set(picks),10-len(picks)))
            scores[key][j] = np.dot(DISCOUNT,[i in truth[u] for i in picks])/DISCOUNT[:len(truth[u])].sum()
    return out,scores


def audit(window):
    names = ["train"] if window=="train" else ["train","valid"]
    target = "valid" if window=="train" else "test"
    users,n,later,sample = [c.combine_chunks().to_numpy(zero_copy_only=False)
                            for c in pq.read_table(CACHE/"people.parquet").columns]
    assert np.array_equal(users,np.arange(len(n)))
    truth = {}
    for u,i,r,t in scan(target):
        keep = sample[u] & (r>=4)
        for a,b in zip(u[keep],i[keep]):
            truth.setdefault(a,set()).add(b)
    cohort = np.array(sorted(truth))
    panel = np.random.default_rng(42).choice(cohort,5000,replace=False)
    arms = arm_masks(sample,n,later,panel)
    total = sum(pq.ParquetFile(CACHE/f"{s}.parquet").metadata.num_rows for s in names)
    uid = np.empty(total,np.int32)
    item = np.empty_like(uid)
    rating = np.empty(total,np.uint8)
    offset = 0
    for name in names:
        for u,i,r,t in scan(name):
            loc = slice(offset,offset+len(i))
            uid[loc],item[loc],rating[loc] = u,i,r
            offset += len(i)
    mat = csr_matrix((rating,(uid,item)),shape=(len(n),NITEMS))
    del uid,item,rating
    assert mat.nnz==total
    neigh,panel_scores = support(panel,arms,mat,truth)
    print(window,"neighbor counts done",flush=True)
    result = {}
    for key,mask in arms.items():
        ids = cohort if key in ("full","eligible","sample") else panel
        values = mat[mask].indices
        freq = np.bincount(values,minlength=NITEMS)
        del values
        events = np.array([i for u in ids for i in truth[u]])
        hits = freq[events]>0
        row = dict(history_rows=int(freq.sum()),history_users=int((mask&(np.diff(mat.indptr)>0)).sum()),
                   items=int((freq>0).sum()),users=len(ids),events=len(events),reachable=int(hits.sum()),
                   panel_reachable=float(np.mean([freq[i]>0 for u in panel for i in truth[u]])),
                   panel_has_neighbor=float((neigh[key]>0).mean()),
                   panel_has_5_neighbors=float((neigh[key]>=5).mean()))
        result[key] = row
        row["panel_cf_ndcg"] = float(panel_scores[key].mean())
        row["panel_cf_vs_sample"] = cf.paired_bootstrap(panel_scores[key],panel_scores["sample"])
        if key in ("sample","eligible","full"):
            train_sizes = n[mask&(n>0)]
            row["training"] = dict(mean=float(train_sizes.mean()),median=float(np.median(train_sizes)),
                                   ten_plus=float((train_sizes>=10).mean()),two_or_less=float((train_sizes<=2).mean()))
        if len(ids)==len(panel):
            continue
        # Evaluate the same recent popularity rule, changing only its input history.
        pop = np.zeros(NITEMS)
        positive = np.zeros(NITEMS)
        for name in names:
            for u,i,r,t in scan(name):
                use = mask[u] & (r>=4)
                np.add.at(pop,i[use],np.exp2((t[use]-1700000000000)/86400000/60))
                np.add.at(positive,i[use],1)
        order = np.lexsort((np.arange(NITEMS),-positive,-pop))
        scores = []
        for u in ids:
            seen = set(mat.indices[mat.indptr[u]:mat.indptr[u+1]])
            ranked = []
            for i in order:
                if i not in seen:
                    ranked.append(i in truth[u])
                    if len(ranked)==10:
                        break
            scores.append((np.dot(DISCOUNT,ranked)/DISCOUNT[:len(truth[u])].sum(),
                           sum(ranked)/len(truth[u]),int(any(ranked))))
        row.update(ndcg=float(np.mean(scores,axis=0)[0]),recall=float(np.mean(scores,axis=0)[1]),
                   hit_users=int(np.sum(scores,axis=0)[2]))
        print(key,row,flush=True)
    original = json.loads((OUT/f"{window}.json").read_text())
    assert result["sample"]["reachable"]==original["positive_events"]-original["cold_events"]
    assert abs(result["sample"]["ndcg"]-original["segments"]["all"]["metrics"]["recent"]["all"]["ndcg"])<1e-10
    assert np.all(neigh["full"]>=neigh["eligible"]) and np.all(neigh["eligible"]>=neigh["sample"])
    return result


if __name__=="__main__":
    for window in ["train","train_valid"]:
        data = audit(window)
        (OUT/f"support_{window}.json").write_text(json.dumps(data,indent=2))
