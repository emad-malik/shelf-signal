"""Build the complete Electronics train graph and validation labels, without test access."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/phase2"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(raw, split, expected):
    name = f"Electronics.{split}.csv"
    for path in (raw / name, raw / "benchmark/5core/timestamp" / name):
        if path.is_file() and digest(path) == expected:
            print("Verified", path, flush=True)
            return path
    target = CACHE / name
    if target.is_file() and digest(target) == expected:
        return target
    url = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
           "resolve/main/benchmark/5core/timestamp/" + name)
    tmp = target.with_suffix(".part")
    subprocess.run(["curl", "-fL", "--retry", "3", url, "-o", str(tmp)], check=True)
    if digest(tmp) != expected:
        raise ValueError(f"Unexpected source hash for {split}")
    tmp.replace(target)
    return target


def build(files, dest):
    db = duckdb.connect()
    q = db.execute
    q("set threads=2; set memory_limit='600MB'; set preserve_insertion_order=false")
    q("set temp_directory=?", [str(dest / "spill")])
    for split, path in files.items():
        db.read_csv(str(path), header=True, all_varchar=True).create_view("csv_" + split)
        q(f"""create temp table {split} as select hash(user_id) uid, parent_asin asin,
              rating::double r, timestamp::bigint t from csv_{split}""")
    cutoff = q("select max(t) from train").fetchone()[0]
    if cutoff >= q("select min(t) from valid").fetchone()[0]:
        raise ValueError("Overlapping time windows")
    q("""create temp table people as select uid, row_number() over(order by uid)::int-1 u
         from (select distinct uid from train union select distinct uid from valid)""")
    q("""create temp table items as select asin, row_number() over(order by asin)::int-1 i
         from (select distinct asin from train)""")
    items = np.asarray(q("select asin from items order by i").fetchnumpy()["asin"], dtype=str)
    n = q("select count(*) from people").fetchone()[0]
    train = q("""select u,i,r::utinyint r,t from train join people using(uid)
                 join items using(asin) order by u,t,i""").fetchnumpy()
    valid = q("""select u,coalesce(i,-1)::int i from
             (select distinct uid,asin from valid where r>=4)
             join people using(uid) left join items using(asin) order by u,i""").fetchnumpy()
    db.close()
    print(len(train["u"]), "history rows,", len(items), "items,", len(valid["u"]), "targets")
    tmp = dest / "building.npz"
    np.savez(tmp, **train, items=items, n=n, vu=valid["u"], vi=valid["i"])
    tmp.replace(dest / "validation.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "results/diagnostics/source.json").read_text())
    build({s: source(args.raw, s, manifest[s]["sha256"]) for s in ("train", "valid")}, CACHE)
