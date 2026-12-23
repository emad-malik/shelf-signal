"""Scorers return a dense batch of catalog scores. Parameters never use targets."""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


def item_model(x, kind):
    # Columns are products. BM25 downweights prolific reviewers and
    # normalizes product length using the product's number of reviewers.
    y = x.copy()
    freq = np.asarray(x.sum(0)).ravel()
    if kind == "bm25":
        degree = np.diff(x.indptr)
        idf = np.log((1 + (degree > 0).sum()) / (1 + degree))
        scale = 2.2 / (1 + 1.2 * (.25 + .75 * freq / freq.mean()))
        y.data *= np.repeat(idf, degree) * scale[y.indices]
    elif kind == "cosine":
        y.data /= np.sqrt(freq[y.indices])
    trans = y.T.tocsr()

    def score(users):
        seeds = x[users]
        if kind != "jaccard":
            return ((seeds @ trans) @ y).toarray()
        out = np.zeros((len(users), x.shape[1]), np.float32)
        for start in range(0, seeds.nnz, 64):
            ids = seeds.indices[start:start+64]
            co = (trans[ids] @ x).tocoo()
            co.data /= freq[ids[co.row]] + freq[co.col] - co.data
            owner = np.searchsorted(seeds.indptr[1:], start + np.arange(len(ids)), side="right")
            weights = sp.csr_matrix((np.ones(len(ids), np.float32), (owner, np.arange(len(ids)))),
                                    shape=(len(users), len(ids)))
            out += (weights @ co).toarray()
        return out
    return score


def solve(x, factors, alpha, reg):
    # Exact implicit ALS normal equations. Bucket by degree to bound padding.
    d = factors.shape[1]
    device = factors.device
    base = factors.T @ factors + reg * torch.eye(d, device=device)
    result = factors.new_zeros((x.shape[0], d))
    degree = np.diff(x.indptr)
    width = 1
    while width <= 2 * degree.max():
        ids = np.flatnonzero((degree > width//2) & (degree <= width))
        block = max(1, min(8192, 16000000 // (d*d + width*d)))
        for start in range(0, len(ids), block):
            rows = ids[start:start+block]
            offset = np.arange(width)
            mask = offset < degree[rows, None]
            loc = x.indptr[rows, None] + np.where(mask, offset, 0)
            idx = torch.as_tensor(x.indices[loc], device=device, dtype=torch.long)
            weight = torch.as_tensor(x.data[loc] * mask, device=device).unsqueeze(-1)
            v = factors[idx]
            a = base + v.transpose(1, 2) @ (alpha * weight * v)
            b = ((weight.gt(0) + alpha * weight) * v).sum(1)
            chol, info = torch.linalg.cholesky_ex(a)
            if info.any():
                raise ArithmeticError("ALS factorization failed, increase regularization")
            result[torch.as_tensor(rows, device=device)] = torch.cholesky_solve(
                b.unsqueeze(-1), chol).squeeze(-1)
        width *= 2
    return result


def als(x, args):
    xt = x.T.tocsr()
    items = torch.randn(x.shape[1], args.dim, device=args.device) * .01
    for epoch in range(args.epochs):
        users = solve(x, items, args.alpha, args.reg)
        items = solve(xt, users, args.alpha, args.reg)
        print("ALS iteration", epoch+1, flush=True)
    return solve(x, items, args.alpha, args.reg), items


def lightgcn(x, args):
    # Full-graph propagation per optimizer step, large sampled BPR batches.
    n, m = x.shape
    u, i = x.nonzero()
    graph = sp.bmat([[None, x], [x.T, None]], format="coo")
    inv = np.maximum(1, np.asarray(graph.sum(1)).ravel()) ** -.5
    indices = torch.as_tensor(np.stack([graph.row, graph.col]), device=args.device, dtype=torch.long)
    values = torch.as_tensor(inv[graph.row] * inv[graph.col], device=args.device)
    adj = torch.sparse_coo_tensor(indices, values, graph.shape).coalesce()
    del indices, graph, values
    emb = torch.nn.Parameter(torch.randn(n+m, args.dim, device=args.device) * .05)
    opt = torch.optim.Adam([emb], lr=.01)
    rng = np.random.default_rng(args.seed)
    keys = u.astype(np.int64)*m+i

    def propagate():
        z = total = emb
        for _ in range(args.layers):
            z = torch.sparse.mm(adj, z)
            total = total + z
        return total / (1 + args.layers)

    for step in range(args.steps):
        loc = rng.integers(len(u), size=min(262144, len(u)))
        a, b = u[loc], i[loc]
        c = rng.integers(m, size=len(a))
        match = np.searchsorted(keys, a.astype(np.int64)*m+c)
        keep = keys[match.clip(max=len(keys)-1)] != a.astype(np.int64)*m+c
        a,b,c = [torch.as_tensor(v[keep], device=args.device, dtype=torch.long)
                 for v in (a,b+n,c+n)]
        if not len(a):
            raise ValueError("No negative items in sampled batch")
        opt.zero_grad(set_to_none=True)
        z = propagate()
        loss = F.softplus((z[a]*(z[c]-z[b])).sum(1)).mean()
        loss = loss + 1e-4 * sum(emb[v].square().sum(1).mean() for v in (a,b,c))
        loss.backward()
        opt.step()
        if step % 5 == 0:
            print("LightGCN step", step+1, "loss", loss.item(), flush=True)
    with torch.no_grad():
        return propagate().split([n,m])


def content(path, items, kind, device):
    import json
    from sklearn.feature_extraction.text import TfidfVectorizer
    index = {key: j for j,key in enumerate(items)}
    docs = [""] * len(items)
    with open(path, encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            j = index.get(row["parent_asin"])
            if j is not None:
                docs[j] = " ".join([row.get("title") or "", *(row.get("categories") or [])]).strip()
    print("Products with text", sum(map(bool, docs)), flush=True)
    if kind == "tfidf":
        return TfidfVectorizer(dtype=np.float32, max_features=150000).fit_transform(docs)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    vectors = model.encode(docs, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
    vectors[np.array([not s for s in docs])] = 0
    return vectors
