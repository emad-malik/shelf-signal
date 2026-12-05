#!/usr/bin/env python3
"""Clustering comparison, plan step 3: a small, dataset-specific adaptation of Deep
Embedded Clustering (Xie et al., 2016) on the same 20 input components as the other
methods. Not a reproduction of the original architecture. Runs on CPU (torch).

Fixed recipe (decided before running; not tuned):
  autoencoder   20 -> 64 -> 32 -> 10, mirrored decoder, ReLU hidden layers, linear
                embedding and linear reconstruction output; inputs are the raw PCs
  pretraining   MSE, Adam lr 1e-3, batch 256, at most 100 epochs; 10% of users held out
                (seeded); stop when held-out loss has not improved by >= 0.1% for 10
                epochs; restore the best epoch. Checkpoint saved per seed and reused
                for every K (models/dec/<history>/ae_s<seed>.pt)
  init          K-Means (n_init=20, same seed) in the pretrained 10-d embedding
  refinement    Student-t soft assignments (alpha=1), sharpened target p = q^2/f
                (renormalized), KL(P||Q) on encoder + centers, SGD lr 0.01 momentum 0.9,
                batch 256; target recomputed on all users before each epoch; stop when
                < 0.1% of labels change between target updates, at most 100 updates
  labels        argmax q

Also saved, at no extra cost: aekm_k<K> = the K-Means initialization labels on the
pretrained embedding (plan step 6: autoencoder + K-Means vs DEC).

    py -3.12 scripts/27_dec_clusters.py --sample 10000          # timing run, saves nothing
    py -3.12 scripts/27_dec_clusters.py                         # seed 0, K = 5 and 10
    py -3.12 scripts/27_dec_clusters.py --seeds 1 2 --ks 5      # seed repeats of a selected K

Never reads targets. Clustering diagnostics are computed in the shared 20-PC space; the
native-embedding silhouette is reported separately.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import polars as pl
import sklearn
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch import nn

import clustercommon as C

ARCH = (20, 64, 32, 10)
BATCH = 256
PRE_LR = 1e-3
PRE_MAX_EPOCHS = 100
PRE_PATIENCE = 10
PRE_MIN_REL_IMPROVEMENT = 1e-3
PRE_VAL_SHARE = 0.10
INIT_N_INIT = 20
ALPHA = 1.0
DEC_LR = 0.01
DEC_MOMENTUM = 0.9
DEC_MAX_UPDATES = 100
DEC_TOL = 0.001


class AE(nn.Module):
    def __init__(self, dims=ARCH):
        super().__init__()
        enc, dec = [], []
        for i in range(len(dims) - 1):
            enc.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                enc.append(nn.ReLU())
        rd = dims[::-1]
        for i in range(len(rd) - 1):
            dec.append(nn.Linear(rd[i], rd[i + 1]))
            if i < len(rd) - 2:
                dec.append(nn.ReLU())
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def embed(encoder, X, chunk=65536):
    encoder.eval()
    with torch.no_grad():
        return torch.cat([encoder(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def pretrain(X, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = int(round(PRE_VAL_SHARE * len(X)))
    va, tr = torch.from_numpy(perm[:n_val]), torch.from_numpy(perm[n_val:])
    model = AE()
    opt = torch.optim.Adam(model.parameters(), lr=PRE_LR)
    loss_fn = nn.MSELoss()
    best, best_state, best_epoch, wait, hist = float("inf"), None, -1, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(PRE_MAX_EPOCHS):
        model.train()
        order = tr[torch.randperm(len(tr), generator=g)]
        tot = 0.0
        for i in range(0, len(order), BATCH):
            xb = X[order[i:i + BATCH]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(X[va]), X[va]).item()
        hist.append({"epoch": ep + 1, "train_mse": tot / len(tr), "val_mse": vl})
        if vl < best * (1 - PRE_MIN_REL_IMPROVEMENT):
            best, best_state, best_epoch, wait = vl, copy.deepcopy(model.state_dict()), ep + 1, 0
        else:
            wait += 1
            if wait >= PRE_PATIENCE:
                break
    model.load_state_dict(best_state)
    info = {"epochs_run": len(hist), "best_epoch": best_epoch, "best_val_mse": best,
            "stopped_early": len(hist) < PRE_MAX_EPOCHS, "history": hist,
            "input_variance": float(X.var(dim=0).sum().item())}
    return model, info


def soft_assign(z, mu):
    d = ((z.unsqueeze(1) - mu.unsqueeze(0)) ** 2).sum(dim=2)
    q = (1.0 + d / ALPHA) ** (-(ALPHA + 1) / 2)
    return q / q.sum(dim=1, keepdim=True)


def target_distribution(q):
    w = q ** 2 / q.sum(dim=0)
    return w / w.sum(dim=1, keepdim=True)


def dec_refine(ae, X, k, seed):
    torch.manual_seed(seed)
    encoder = copy.deepcopy(ae.encoder)
    z0 = embed(encoder, X).numpy()
    km = KMeans(n_clusters=k, n_init=INIT_N_INIT, random_state=seed).fit(z0)
    init_labels = km.labels_.copy()
    mu = nn.Parameter(torch.tensor(km.cluster_centers_, dtype=torch.float32))
    opt = torch.optim.SGD(list(encoder.parameters()) + [mu], lr=DEC_LR, momentum=DEC_MOMENTUM)
    g = torch.Generator().manual_seed(seed)
    prev, changes, converged = init_labels, [], False
    for it in range(DEC_MAX_UPDATES):
        with torch.no_grad():
            q = soft_assign(embed(encoder, X), mu)
            p = target_distribution(q)
            lab = q.argmax(dim=1).numpy()
        delta = float((lab != prev).mean())
        changes.append(delta)
        prev = lab
        if it > 0 and delta < DEC_TOL:
            converged = True
            break
        encoder.train()
        order = torch.randperm(len(X), generator=g)
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            qb = soft_assign(encoder(X[b]), mu)
            loss = nn.functional.kl_div(qb.log(), p[b], reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        z = embed(encoder, X)
        q = soft_assign(z, mu)
    labels = q.argmax(dim=1).numpy()
    info = {"init_kmeans_inertia": float(km.inertia_), "target_updates": len(changes), "label_change_history": changes,
            "converged": converged, "max_updates": DEC_MAX_UPDATES, "tol": DEC_TOL,
            "mean_max_q": float(q.max(dim=1).values.mean().item()),
            "label_agreement_with_init_ari": None}
    return labels, q.max(dim=1).values.numpy(), z.numpy(), z0, init_labels, info


def native_silhouette(Z, labels):
    if len(np.unique(labels)) < 2:
        return None
    n = min(C.SILHOUETTE_SAMPLE, len(labels))
    return float(silhouette_score(Z, labels, sample_size=n, random_state=C.SILHOUETTE_SEED))


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=["train", "train_valid"], default="train")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--ks", type=int, nargs="+", default=[5, 10])
    p.add_argument("--sample", type=int, default=0, help="train on a random subset to time the recipe; saves nothing")
    p.add_argument("--retrain", action="store_true", help="ignore a saved pretrained checkpoint")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    from sklearn.metrics import adjusted_rand_score

    Xn, profile, settings = C.load_user_pcs(a.history)
    if a.sample:
        idx = np.sort(np.random.default_rng(0).choice(len(Xn), a.sample, replace=False))
        Xn, profile = Xn[idx], profile.select(pl.all().gather(idx))
    X = torch.from_numpy(Xn.astype(np.float32))
    print(f"users: {len(X)}  torch {torch.__version__}  threads {torch.get_num_threads()}"
          + ("  (SAMPLE RUN, nothing saved)" if a.sample else ""))
    ckdir = root / "models" / "dec" / a.history

    for seed in a.seeds:
        ck = ckdir / f"ae_s{seed}.pt"
        meta = {"arch": ARCH, "users": len(X), "seed": seed, "history": a.history}
        t0 = time.time()
        if ck.exists() and not a.retrain and not a.sample:
            saved = torch.load(ck, weights_only=False)
            assert saved["meta"] == meta, f"checkpoint {ck} was made with different settings: {saved['meta']}"
            ae = AE()
            ae.load_state_dict(saved["state"])
            pre_info = saved["info"] | {"loaded_from_checkpoint": True}
        else:
            ae, pre_info = pretrain(X, seed)
            if not a.sample:
                ckdir.mkdir(parents=True, exist_ok=True)
                torch.save({"state": ae.state_dict(), "meta": meta, "info": pre_info}, ck)
        pre_s = time.time() - t0
        print(f"seed {seed}: pretraining {pre_s:.1f}s, best epoch {pre_info['best_epoch']} of "
              f"{pre_info['epochs_run']}, held-out MSE {pre_info['best_val_mse']:.4f} "
              f"(input variance {pre_info['input_variance']:.4f})")

        for k in a.ks:
            t1 = time.time()
            labels, maxq, Z, Z0, init_labels, info = dec_refine(ae, X, k, seed)
            dec_s = time.time() - t1
            info["label_agreement_with_init_ari"] = float(adjusted_rand_score(init_labels, labels))
            for config, lab, extra, emb, fit_s, finfo in [
                (f"aekm_k{k}", init_labels, {}, Z0, None, {"note": "K-Means init on the pretrained embedding, before DEC refinement"}),
                (f"dec_k{k}", labels, {"max_q": maxq.astype(np.float32)}, Z, dec_s, info),
            ]:
                diag = C.diagnostics(Xn, lab, profile)
                sil_native = native_silhouette(emb, lab)
                print(f"  {C.set_name(config, seed):16s} clusters {diag['n_clusters']:3d}  largest {diag['largest_cluster_share']:.3f}  "
                      f"sil20 {diag['silhouette_sampled']}  sil_native {sil_native}  "
                      + (f"updates {info['target_updates']} converged {info['converged']}  {dec_s:.1f}s" if config.startswith("dec") else ""))
                if a.sample:
                    continue
                C.save_labels(a.history, config, seed, lab, extra)
                C.write_diag(a.history, config, seed, {
                    "config": config, "family": config.split("_")[0], "seed": seed, "history_window": a.history,
                    "params": {"k": k, "arch": ARCH, "batch": BATCH, "pretrain_lr": PRE_LR, "pretrain_max_epochs": PRE_MAX_EPOCHS,
                               "pretrain_patience": PRE_PATIENCE, "pretrain_min_rel_improvement": PRE_MIN_REL_IMPROVEMENT,
                               "init_n_init": INIT_N_INIT, "alpha": ALPHA, "dec_lr": DEC_LR, "dec_momentum": DEC_MOMENTUM,
                               "dec_max_updates": DEC_MAX_UPDATES, "dec_tol": DEC_TOL},
                    "fit_seconds": fit_s, "pretrain_seconds": pre_s, "pretrain_info": pre_info, "fit_info": finfo,
                    "checkpoint": str(ck.relative_to(root)), "space": "shared 20-PC user space",
                    "native_embedding_silhouette_sampled": sil_native, "representation": settings,
                    "torch": torch.__version__, "sklearn": sklearn.__version__, "clustering": diag})


if __name__ == "__main__":
    main()
