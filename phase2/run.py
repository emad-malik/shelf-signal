"""Full catalog validation. From the repository root run python phase2/run.py --help."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import scipy.sparse as sp
import torch

from prepare import CACHE
from models import als, item_model, lightgcn
from profiles import PROFILES, TEXT, metadata, encode, profile_scores, text_scores
from fusion import combine, normalize

METHODS = ["recent", "cosine", "jaccard", "bm25", "als", "lightgcn", "tfidf", "semantic"]
K = 500
DECAY = {f"als_{days}d": days for days in (30,60,90,180,365)}
METHODS.extend(DECAY)
METHODS.extend([*PROFILES,"semantic_time"])
SUITE = ["als",*DECAY,"lightgcn",*PROFILES,*TEXT]
SOURCES = {"recent","als","als_90d","lightgcn","l3_time_4","semantic","tfidf"}


def decayed(x, ages, days):
    weighted = x.copy()
    # Keep binary preference = 1 even when the extra confidence is tiny.
    weighted.data = np.exp2(np.maximum(-100, -ages/days)).astype(np.float32)
    return weighted


def complement(recent, ranked, native, targets):
    """Separate larger-pool headroom from a fixed-budget 450+50 policy."""
    full, extra, swaps, gains, losses = [], [], [], [], []
    for base, row, count, truth in zip(recent, ranked, native, targets):
        own = row[:count]
        new = own[~np.isin(own,base)]
        n = min(50,len(new))
        added = np.isin(new,truth)
        lost = np.isin(base[K-n:],truth).sum()
        gained = added[:n].sum()
        full.append(np.isin(base,truth).sum()/len(truth))
        extra.append(added.sum()/len(truth))
        swaps.append((gained-lost)/len(truth))
        gains.append(gained)
        losses.append(lost)
    return dict(union_recall=float(np.mean(full)+np.mean(extra)),
                users_with_new_hits=int(np.count_nonzero(extra)),
                fixed_recall=float(np.mean(full)+np.mean(swaps)),
                gained_pairs=int(sum(gains)), lost_pairs=int(sum(losses)),
                paired_change=compare(np.asarray(swaps)))


def rank(scores, history, popular, positive_only, empty=None, unsupported=None):
    """Retain unsupported slots separately from recent-popularity backfill."""
    if not np.isfinite(scores).all():
        raise ArithmeticError("Non-finite recommendation scores")
    scores[history.nonzero()] = -np.inf
    if empty is not None:
        scores[empty] = -np.inf
    if unsupported is not None:
        scores[:,unsupported] = -np.inf
    picks = np.empty((len(scores), K), np.int32)
    native = np.zeros(len(scores), int)
    for j, row in enumerate(scores):
        seen = history.indices[history.indptr[j]:history.indptr[j+1]]
        candidates = np.flatnonzero(row > (0 if positive_only else -np.inf))
        if len(candidates) > K:
            pivot = np.partition(row[candidates], -K)[-K]
            better = candidates[row[candidates] > pivot]
            candidates = np.r_[better, candidates[row[candidates] == pivot][:K-len(better)]]
        ids = candidates[np.lexsort((candidates, -row[candidates]))]
        native[j] = len(ids)
        if len(ids) < K:
            skip = np.r_[seen, ids]
            pool = popular[:K+len(skip)]
            ids = np.r_[ids, pool[~np.isin(pool, skip)][:K-len(ids)]]
        picks[j] = ids
    return picks, native


def evaluate(ranked, native, targets, lengths, catalog):
    hits = np.stack([np.isin(row, t) for row,t in zip(ranked, targets)])
    total = np.array(list(map(len, targets)))
    reachable = np.array([(t>=0).sum() for t in targets])
    discounts = 1 / np.log2(np.arange(2,12))
    top = hits[:,:10]
    dcg = top @ discounts
    ndcg = dcg / discounts.cumsum()[np.minimum(total,10)-1]
    retrieved = hits & (np.arange(K) < native[:,None])

    def stats(mask, denom):
        if not mask.any():
            return None
        h = top[mask]
        size = denom[mask]
        result = dict(users=int(mask.sum()), hit10=float(h.any(1).mean()),
                      ndcg10=float((dcg[mask]/discounts.cumsum()[np.minimum(size,10)-1]).mean()),
                      precision10=float(h.mean()), mrr10=float((h.any(1)/(h.argmax(1)+1)).mean()),
                      catalog_coverage10=len(np.unique(ranked[mask,:10]))/catalog,
                      supported_users=float((native[mask]>0).mean()),
                      fill10=float(1-np.minimum(native[mask],10).mean()/10))
        for k in (10,50,100,500):
            result[f"recall{k}"] = float((hits[mask,:k].sum(1)/size).mean())
            result[f"before_fill_recall{k}"] = float((retrieved[mask,:k].sum(1)/size).mean())
        return result

    groups = {"all": lengths>=0, "zero": lengths==0, "one": lengths==1,
              "2-5": (lengths>=2)&(lengths<=5), "6-10": (lengths>=6)&(lengths<=10),
              "11+": lengths>10}
    return {**{k:stats(v,total) for k,v in groups.items()},
            "in_catalog":stats(reachable>0,reachable)}, ndcg


def compare(diff):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(diff, len(diff)).mean() for _ in range(2000)])
    return dict(gain=float(diff.mean()), ci95=np.quantile(means,[.025,.975]).tolist())


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU visible. Check nvidia-smi and your PyTorch environment.")
    torch.set_num_threads(args.threads)
    data = np.load(args.data)
    u,i,r,t = (data[k] for k in ("u","i","r","t"))
    vu,vi,items = (data[k] for k in ("vu","vi","items"))
    shape = int(data["n"]), len(items)
    seen = sp.csr_matrix((np.ones(len(u),np.uint8),(u,i)),shape=shape)
    assert seen.nnz == len(u)
    pos = r>=4
    x = sp.csr_matrix((pos.astype(np.float32),(u,i)),shape=shape)
    x.eliminate_zeros()
    no_positive = np.diff(x.indptr)==0
    no_edges = np.bincount(x.indices,minlength=shape[1])==0
    trend = np.bincount(i[pos], np.exp2((t[pos]-t.max())/86400000/60), minlength=shape[1])
    popular = np.lexsort((np.arange(shape[1]),-np.bincount(x.indices,minlength=shape[1]),-trend))
    cohort = np.unique(vu)
    panel = np.random.default_rng(args.seed).permutation(cohort)[:args.users]
    left,right = np.searchsorted(vu,panel), np.searchsorted(vu,panel,side="right")
    targets = [vi[a:b] for a,b in zip(left,right)]
    lengths = np.diff(seen.indptr)[panel]
    if lengths.max()+K > shape[1]:
        raise ValueError("Too few unseen products for a top-500 evaluation")
    warm = vi>=0
    assert not np.asarray(seen[vu[warm],vi[warm]]).any(), "Repeated review targets"
    same_time = (u[1:]==u[:-1]) & (t[1:]==t[:-1])
    counts = np.diff(seen.indptr)
    info = dict(history=len(u), catalog=len(items), positive=x.nnz, cohort=len(cohort),
                panel=len(panel), panel_targets=int((right-left).sum()),
                train_users=int((counts>0).sum()), median_history=float(np.median(counts[counts>0])),
                ten_plus=float((counts[counts>0]>=10).mean()),
                tied_transitions=float(same_time.sum()/max(1,len(u)-(counts>0).sum())))
    print(info, flush=True)
    if any(m in DECAY or m in PROFILES or m=="semantic_time" for m in args.models):
        # Align timestamps with sorted CSR entries, independent of input order.
        days = sp.csr_matrix((((t.max()-t[pos])/86400000).astype(np.float32),
                              (u[pos],i[pos])),shape=shape)
        assert np.array_equal(days.indices,x.indices) and np.array_equal(days.indptr,x.indptr)
        ages = days.data
        del days
    del u,i,r,t,pos,counts,same_time
    args.out.mkdir(exist_ok=True,parents=True)
    baseline = None
    plain_als = None
    fusion = {}
    docs = None
    vec = None
    timed = None
    combined = {}
    learn = getattr(args,"learn",False)
    suite = getattr(args,"suite",False)
    methods = list(dict.fromkeys(["recent", *args.models]))
    if args.fuse:
        if len(methods)<2:
            raise ValueError("Select at least one personalized model for fusion")
        methods.extend(["rrf","weighted"])
        if learn:
            methods.append("lambdarank")
    for name in methods:
        latent = name in ("als","lightgcn") or name in DECAY
        print("Starting", name, flush=True)
        start = time.perf_counter()
        torch.manual_seed(args.seed)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if name in PROFILES or name in TEXT:
            if docs is None:
                docs,codes,info["metadata"] = metadata(args.meta,items)
            if timed is None and (name in PROFILES or name=="semantic_time"):
                timed = decayed(x,ages,90)
        keep = args.fuse and (not suite or name in SOURCES) and name not in ("rrf","weighted","lambdarank")
        if name == "recent":
            scorer = None
        elif name in ("cosine","bm25","jaccard"):
            scorer = item_model(x,name)
        elif latent:
            graph = decayed(x,ages,DECAY[name]) if name in DECAY else x
            user_vec,item_vec = (lightgcn if name=="lightgcn" else als)(graph,args)
            del graph
            def scorer(ids):
                return (user_vec[torch.as_tensor(ids,device=args.device)] @ item_vec.T).cpu().numpy()
        elif name in ("rrf","weighted","lambdarank"):
            if not combined:
                combined,union = combine(fusion,targets,lengths,learn)
            scorer = None
        elif name in PROFILES:
            key,mode,strength = PROFILES[name]
            history = timed if mode=="time" else x
            scorer = lambda ids: profile_scores(history[ids],codes[key],trend,strength)
        else:
            if name=="tfidf":
                sparse_text = encode(docs,name,args.device)
                scorer = lambda ids: text_scores(x[ids],sparse_text,None)
            else:
                if vec is None:
                    features = encode(docs,name,args.device)
                    vec = torch.as_tensor(features, device=args.device)
                history = timed if name=="semantic_time" else x
                scorer = lambda ids: text_scores(history[ids],features,vec,trend if name=="semantic_time" else None)
        trained = time.perf_counter()
        ranked = np.empty((len(panel),K),np.int32)
        native = np.empty(len(panel),int)
        if keep:
            raw = np.zeros_like(ranked,dtype=np.float64)
        for begin in range(0,len(panel),args.batch):
            sl = slice(begin,begin+args.batch)
            ids = panel[sl]
            if name in combined:
                ranked[sl] = combined[name][sl]
                empty = no_positive[ids]
                ranked[sl][empty] = recent[sl][empty]
                native[sl] = K
                continue
            if name=="recent":
                for j,uid in enumerate(ids,begin):
                    old = seen.indices[seen.indptr[uid]:seen.indptr[uid+1]]
                    pool = popular[:K+len(old)]
                    ranked[j] = pool[~np.isin(pool,old)][:K]
                native[sl] = K
                if keep:
                    raw[sl] = trend[ranked[sl]]
                continue
            scores = scorer(ids)
            # Latent factors may produce negative scores. Empty profiles need fallback.
            ranked[sl],native[sl] = rank(scores,seen[ids],popular,not latent,
                                         no_positive[ids] if latent else None,
                                         no_edges if latent else None)
            if name in PROFILES or name=="semantic_time":
                empty = no_positive[ids]
                ranked[sl][empty] = recent[sl][empty]
                native[sl][empty] = 0
            if keep:
                selected = np.take_along_axis(scores,ranked[sl],axis=1)
                raw[sl] = np.where(np.arange(K)<native[sl,None],selected,0)
        elapsed = time.perf_counter()-trained
        assert not np.any(np.diff(np.sort(ranked,axis=1),axis=1)==0)
        assert not seen[panel[:,None],ranked].count_nonzero()
        if name!="recent":
            assert np.array_equal(ranked[no_positive[panel]],recent[no_positive[panel]])
        metrics, values = evaluate(ranked,native,targets,lengths,len(items))
        if baseline is None:
            baseline = values
            recent = ranked
        if keep:
            fusion[name] = (ranked,native,normalize(raw,native))
            del raw
        report = dict(model=name, data=info, config={k:v for k,v in vars(args).items()
                      if k not in ("data","meta","out")}, metrics=metrics,
                      paired_ndcg10_vs_recent=compare(values-baseline),
                      setup_seconds=trained-start, ranking_seconds=elapsed,
                      gpu=torch.cuda.get_device_name() if args.device=="cuda" else None,
                      peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else 0,
                      torch=torch.__version__, numpy=np.__version__)
        if name!="recent":
            report["complement"] = complement(recent,ranked,native,targets)
        if name in combined:
            report["pool"] = union
        if name=="als":
            plain_als = values
        if name in DECAY and plain_als is not None:
            report["paired_ndcg10_vs_als"] = compare(values-plain_als)
        path = args.out / f"{name}.json"
        path.with_suffix(".tmp").write_text(json.dumps(report,default=str,indent=2,allow_nan=False))
        path.with_suffix(".tmp").replace(path)
        print(name, metrics["all"], report["paired_ndcg10_vs_recent"],flush=True)
        del scorer
        if latent:
            del user_vec,item_vec
        if name=="tfidf":
            del sparse_text


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=METHODS, default=["cosine","bm25","als"])
    p.add_argument("--device", choices=["cuda","cpu"],default="cuda")
    p.add_argument("--data", type=Path,default=CACHE/"validation.npz")
    p.add_argument("--meta", type=Path,default=CACHE.parents[1]/"raw/meta_Electronics.jsonl")
    p.add_argument("--out", type=Path,default=CACHE/"runs/default")
    p.add_argument("--fuse",action="store_true")
    p.add_argument("--learn",action="store_true",help="Two-fold validation cross-fit of LambdaRank")
    p.add_argument("--suite",action="store_true",help="All A-D models with prespecified fusion sources")
    for key,default in dict(users=5000,batch=32,seed=42,threads=4,dim=64,epochs=5,
                            layers=2,steps=50,alpha=20,reg=.1).items():
        p.add_argument("--"+key,type=type(default),default=default)
    args = p.parse_args()
    if args.suite:
        args.models = SUITE
    args.fuse = args.fuse or args.learn or args.suite
    if min(args.users,args.batch,args.dim,args.epochs,args.layers,args.steps,args.threads,args.alpha,args.reg)<=0:
        p.error("All sizes and regularization parameters must be positive")
    return args


if __name__=="__main__":
    run(options())
