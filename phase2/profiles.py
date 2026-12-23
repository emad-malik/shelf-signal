"""Training-only item metadata and personalized popularity signals."""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

PROFILES = {f"{key}_{mode}_{strength}": (key, mode, strength)
            for key in ("l2", "l3", "brand")
            for mode in ("plain", "time") for strength in (1, 4)}
TEXT = ("tfidf", "semantic", "semantic_time")


def metadata(path, items):
    index = {key: j for j,key in enumerate(items)}
    docs = [""] * len(items)
    codes = {k:np.zeros(len(items),np.int32) for k in ("l2","l3","brand")}
    vocab = {k:{} for k in codes}
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            j = index.get(row.get("parent_asin"))
            if j is None:
                continue
            cats = [str(v).strip() for v in row.get("categories") or []]
            details = row.get("details") or {}
            brand = row.get("brand") or (details.get("Brand") if isinstance(details,dict) else "")
            brand = str(brand or "").strip().casefold()
            desc = row.get("description") or []
            if isinstance(desc,list):
                desc = " ".join(map(str,desc))
            docs[j] = " ".join([row.get("title") or "",brand,*cats,str(desc)[:300]]).strip()
            fields = {"brand":brand if brand not in ("unknown","generic","n/a") else ""}
            for level in (2,3):
                if len(cats)>=level and all(cats[:level]):
                    fields[f"l{level}"] = tuple(cats[:level])
            for k,v in fields.items():
                if v:
                    codes[k][j] = vocab[k].setdefault(v,len(vocab[k])+1)
    counts = {k:int(np.count_nonzero(v)) for k,v in codes.items()}
    counts["text"] = sum(map(bool,docs))
    if not counts["text"]:
        raise ValueError("No matching product text. Check Electronics metadata.")
    print("Products with metadata",counts,flush=True)
    return docs,codes,counts


def profile_scores(history, codes, trend, strength):
    # Unknown metadata is never treated as a shared preference.
    out = np.empty((history.shape[0],len(codes)),np.float64)
    for j in range(history.shape[0]):
        sl = slice(history.indptr[j],history.indptr[j+1])
        affinity = np.bincount(codes[history.indices[sl]],history.data[sl].astype(float),
                               minlength=int(codes.max())+1)
        affinity[0] = 0
        if affinity.sum():
            affinity /= affinity.sum()
        out[j] = trend * (1 + strength * affinity[codes])
    return out


def encode(docs, kind, device):
    if kind=="tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        return TfidfVectorizer(dtype=np.float32,max_features=150000).fit_transform(docs)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device=device)
    vectors = model.encode(docs,batch_size=128,show_progress_bar=True,normalize_embeddings=True)
    vectors[np.array([not s for s in docs])] = 0
    return vectors


def text_scores(history, features, vec, trend=None):
    if sp.issparse(features):
        return ((history @ features) @ features.T).toarray()
    user = torch.as_tensor(history @ features,device=vec.device)
    norm = torch.linalg.vector_norm(user,dim=1,keepdim=True)
    user = user / norm.clamp_min(torch.finfo(user.dtype).tiny)
    similarities = (user @ vec.T).cpu().numpy()
    if trend is None:
        return similarities
    return trend * (1 + 4*np.maximum(similarities,0))
