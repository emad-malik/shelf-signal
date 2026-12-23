"""Verify the original sample and build disk-backed integer IDs for the support audit."""
import hashlib
import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
OUT = ROOT/"results/diagnostics"
CACHE = DATA/"processed/phase1"
SPLITS = ["train","valid","test"]


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    stats = json.loads((DATA/"processed/Electronics_full_stats.json").read_text())
    db = duckdb.connect()
    q = db.execute
    q("set threads=2; set memory_limit='480MB'; set preserve_insertion_order=false")
    q(f"set temp_directory='{CACHE.as_posix()}/spill'")
    q(f"""create temp table sample as select user_id, parent_asin, rating::double r,
        timestamp::bigint t, split from '{DATA.as_posix()}/processed/Electronics_sample_interactions.parquet'""")
    q("create temp table chosen as select distinct user_id from sample")
    q("create temp table raw(uid ubigint, item ubigint, r utinyint check (r between 1 and 5), t bigint, s utinyint)")
    manifest = {}
    for s,name in enumerate(SPLITS):
        f = DATA/"raw"/f"Electronics.{name}.csv"
        if not f.exists():
            f = DATA/"raw/benchmark/5core/timestamp"/f.name
        with f.open("rb") as fh:
            digest = hashlib.file_digest(fh,"sha256").hexdigest()
        print(name, digest,flush=True)
        q(f"""create or replace temp view source as select user_id,parent_asin,
          rating::double r,timestamp::bigint t from read_csv('{f.as_posix()}',header=true,all_varchar=true)""")
        # Check multiset equality on the original string IDs, before compact encoding.
        q("create or replace temp table picked as from source semi join chosen using(user_id)")
        for a,b in [("picked",f"(select * exclude(split) from sample where split='{name}')"),
                    (f"(select * exclude(split) from sample where split='{name}')","picked")]:
            assert q(f"select count(*) from (from {a} except all from {b})").fetchone()[0]==0
        q(f"insert into raw select hash(user_id),hash(parent_asin),r,t,{s} from source")
        rows, users = q(f"select count(*),count(distinct uid) from raw where s={s}").fetchone()
        assert rows==stats["rows"][name] and users==stats["users"][name]
        manifest[name]=dict(rows=rows,users=users,matched=q("select count(*) from picked").fetchone()[0],
                            sha256=digest)
        print(manifest[name],flush=True)
    assert dict(q("select cast(r::double as varchar),count(*) from raw group by r").fetchall())==stats["rating_counts"]
    q("""create temp table people as select uid, row_number() over(order by uid)::integer-1 as u,
        countif(s=0)::int as n,countif(s>0)::int as later from raw group by uid""")
    q("""create temp table products as select distinct_item as item,
         row_number() over(order by distinct_item)::integer-1 as i
         from (select distinct item distinct_item from raw)""")
    # The saved counts use exact IDs. Reject collisions or changed cardinalities.
    assert q("select count(*) from people").fetchone()[0]==stats["users_total"]
    assert q("select count(*) from products").fetchone()[0]==stats["items_total"]
    assert q("select count(*) from people where n>0 and later>0").fetchone()[0]==stats["users_in_train_and_later"]
    print("IDs checked",flush=True)
    q(f"""copy (select u,n,later,chosen.uid is not null as sampled from people
        left join (select hash(user_id) uid from chosen) chosen using(uid) order by u)
        to '{CACHE.as_posix()}/people.parquet' (format parquet)""")
    for s,name in enumerate(SPLITS):
        q(f"""copy (select u,i,r,t from raw join people using(uid) join products using(item)
            where s={s}) to '{CACHE.as_posix()}/{name}.parquet' (format parquet)""")
    manifest["duckdb"] = duckdb.__version__
    manifest["source"] = "McAuley-Lab/Amazon-Reviews-2023/benchmark/5core/timestamp"
    (OUT/"source.json").write_text(json.dumps(manifest,indent=2))
    db.close()


if __name__=="__main__":
    main()
