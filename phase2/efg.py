"""Run E, F and G on the cached Phase 2 validation benchmark."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from fullrank import Candidates, fit, predict, K, SOURCES
from prepare import CACHE
from run import compare
from tuning import History, BASE, ORIGINAL, DISCOUNT, normalized, parameters, panels, tune, vectors


def save(path,value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def semantic_lists(h,ids,vectors_gpu,vec,configs,orders,k=K):
    seen = h.seen[ids]
    similarities = {}
    result = {}
    for name,(days,half,alpha,threshold) in configs.items():
        if half and half not in similarities:
            profiles = normalized(h.profile(ids,half),vec)
            similarities[half] = (torch.as_tensor(profiles,device=vectors_gpu.device) @ vectors_gpu.T).cpu().numpy()
        rows = []
        for j in range(len(ids)):
            old = seen.indices[seen.indptr[j]:seen.indptr[j+1]]
            order = orders[days]
            trend = h.trend(days)
            # Keep every item that could possibly overtake the kth unseen item.
            bound = trend[order[k+len(old)-1]]/(1+alpha)
            if alpha:
                pool = order[trend[order]>=bound]
            else:
                pool = order[:k+len(old)]
            pool = pool[~np.isin(pool,old)]
            if alpha:
                sim = similarities[half][j,pool]
                scores = trend[pool]*(1+alpha*np.where(sim>=threshold,np.minimum(sim,1),0))
                pivot = np.partition(scores,-k)[-k]
                best = np.flatnonzero(scores>pivot)
                best = np.r_[best,np.flatnonzero(scores==pivot)[:k-len(best)]]
                pool = pool[best[np.lexsort((best,-scores[best]))]]
            rows.append(pool[:k])
        result[name] = np.stack(rows)
    return result


def metrics(rows,truth):
    hits = np.stack([np.isin(row,t) for row,t in zip(rows,truth)])
    counts = np.array(list(map(len,truth)))
    ndcg = (hits[:,:10] @ DISCOUNT)/DISCOUNT.cumsum()[np.minimum(10,counts)-1]
    return np.column_stack([ndcg,hits[:,:10].any(1),*[hits[:,:k].sum(1)/counts for k in (10,100,500)]])


def assess(engine,model,users,configs,args):
    h = engine.h
    orders = {d:h.order(d) for d,_,_,_ in configs.values()}
    values = {name:[] for name in [*configs,"full_rank"]}
    union,sizes = [],[]
    for start in range(0,len(users),args.batch):
        ids = users[start:start+args.batch]
        targets = h.targets(ids)
        rows = semantic_lists(h,ids,engine.gpu_vec,engine.vec,configs,orders)
        rows["full_rank"],recall,size = predict(engine,model,ids,targets,args.threads)
        union.extend(recall)
        sizes.extend(size)
        for name,r in rows.items():
            assert r.shape==(len(ids),K)
            assert not np.any(np.diff(np.sort(r,axis=1),axis=1)==0)
            assert not h.seen[ids[:,None],r].count_nonzero()
            values[name].append(metrics(r,targets))
        if start%(args.batch*50)==0:
            print("Confirmation shoppers",start,"of",len(users),flush=True)
    arrays = {k:np.concatenate(v) for k,v in values.items()}
    cols = ["ndcg10","hit10","recall10","recall100","recall500"]
    result = dict(users=len(users),mean_pool=float(np.mean(sizes)),union_recall=float(np.mean(union)),
                  sources=SOURCES,models={})
    for name,a in arrays.items():
        m = dict(zip(cols,a.mean(0).tolist()))
        m["vs_tuned"] = compare(a[:,0]-arrays["tuned_pop"][:,0])
        m["vs_recent"] = compare(a[:,0]-arrays["recent"][:,0])
        if name=="tuned_semantic":
            m["vs_matched"] = compare(a[:,0]-arrays["matched_pop"][:,0])
        result["models"][name] = m
    assert result["union_recall"]+1e-10>=result["models"]["full_rank"]["recall500"]
    return result


def run(args):
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True,exist_ok=True)
    cache = args.data.parent/"embeddings"
    cache.mkdir(exist_ok=True)
    data = np.load(args.data)
    sizes = (args.screen,args.select,args.confirm)
    first,second,confirm,rest = panels(data["vu"],sizes)
    docs,codes,coverage,vec = vectors(args.meta,data["items"],cache,args.device)
    h = History(data)
    assert np.array_equal(h.ids,np.arange(len(vec)))
    print("E: screen",len(first),"select",len(second),flush=True)
    ordered = tune(h,first,vec,parameters(),args.out/"screen.json")
    shortlist = [c for c in ordered if c[2]>0][:5]
    shortlist += [c for c in ordered if not c[2]]
    if ORIGINAL not in shortlist:
        shortlist.append(ORIGINAL)
    selected = tune(h,second,vec,shortlist,args.out/"select.json")
    configs = dict(recent=BASE,original=ORIGINAL,
                   tuned_pop=next(c for c in selected if c[2]==0),
                   tuned_semantic=next(c for c in selected if c[2]>0))
    configs["matched_pop"] = (configs["tuned_semantic"][0],0,0,0)
    print("Locked settings",configs,flush=True)
    save(args.out/"locked.json",dict(configs=configs,coverage=coverage,sizes=sizes,
        seed=args.seed,history_end_ms=h.end,options={k:v for k,v in vars(args).items() if not isinstance(v,Path)}))
    del h
    gc.collect()
    print("F: build earlier temporal window",flush=True)
    early = History(data,early=True)
    train = np.random.default_rng(43).permutation(np.unique(early.vu))[:args.fit_users]
    engine = Candidates(early,docs,codes,vec[early.ids],args)
    model,stats = fit(engine,train,args)
    save(args.out/"fit.json",stats)
    model.save_model(str(args.out/"ranker.txt"))
    del engine,early
    gc.collect()
    if args.device=="cuda":
        torch.cuda.empty_cache()
    print("G: score disjoint confirmation panel",flush=True)
    engine = Candidates(History(data),docs,codes,vec,args)
    for label,users in [("confirm",confirm),("remaining",rest)]:
        if label=="remaining" and (not args.remaining or not len(users)):
            break
        report = assess(engine,model,users,configs,args)
        save(args.out/f"{label}.json",report)
        print(label,json.dumps(report,indent=2),flush=True)


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--data",type=Path,default=CACHE/"validation.npz")
    p.add_argument("--meta",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--remaining",action="store_true")
    for key,default in dict(screen=5000,select=20000,confirm=50000,fit_users=10000,
                            dim=64,epochs=5,steps=50,batch=32,threads=4).items():
        p.add_argument("--"+key.replace("_","-"),type=int,default=default)
    args = p.parse_args()
    if any(isinstance(v,int) and not isinstance(v,bool) and v<1 for v in vars(args).values()):
        p.error("Sizes must be positive")
    args.seed,args.alpha,args.reg,args.layers = 42,20,.1,2
    return args


if __name__=="__main__":
    run(options())
