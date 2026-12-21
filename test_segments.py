"""Small deterministic checks for the screening and adaptive policy."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent/"scripts"))
import usercf

exp = usercf.load_script("35_segment_experiments")


def test_exclusions_and_backfill():
    seen = np.zeros((3,50))
    seen[0,:21] = 1
    seen[1,1:4] = 1
    w = SimpleNamespace(B=csr_matrix(seen))
    actual = exp.rank(w, np.arange(3), np.arange(50), np.array([23,-1,0]))
    assert actual[0].tolist() == [23,21,22,*range(24,31)]
    assert actual[1].tolist() == [0,*range(4,13)]
    assert actual[2].tolist() == list(range(10))


def test_decay_and_noise():
    day = 86400000
    h = pl.DataFrame(dict(user_idx=[0,1,2],item_idx=[0,1,2],
                          rating=[4,5,3],timestamp=[0,60*day,60*day]))
    noise, group = exp.preference(h,np.array([-1,0,0]),3)
    assert np.allclose(noise[1],[1/3,2/3,0])
    assert np.array_equal(noise[1],noise[2])
    assert np.array_equal(group[2],[0,1,0])


def test_fold_isolation():
    keys = ["control/0","model/0.1","model/0.5"]
    bands = np.tile(exp.BANDS,2)
    mask = np.arange(6)<3
    v = np.zeros((3,3,6))
    v[1,0,0] = 1
    v[2,0,1:3] = 1
    fixed, adaptive = exp.select(keys,v,mask,bands)
    assert fixed == 2 and list(adaptive.values())==[1,2,2]
    v[0,:,3:] = 100
    assert exp.select(keys,v,mask,bands) == (fixed,adaptive)


if __name__ == "__main__":
    test_exclusions_and_backfill()
    test_decay_and_noise()
    test_fold_isolation()
    print("Ranking, time decay, noise fallback and fold isolation passed")
