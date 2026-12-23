"""Rank historical electronics for fictional shoppers. No customer records required."""
import json
import math
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
bundle = json.loads((ROOT/"picks.json").read_text(encoding="utf8"))
catalog = {p["item"]: p for p in bundle["items"]}
profiles = [
    ("Guest", []),
    ("Maya", [("B08XNCHTCY", 21), ("B07ZPC9QD4", 420)]),
    ("Omar", [("B08YFJYD5Z", 150)]),
    ("Zara", [("B08T4FH9Y8", 30), ("B0C1VP1GGK", 500)]),
    ("Ali", [("B07HZLHPKP", 290)]),
]
app = FastAPI(title="Signal · Electronics")


@app.get("/")
def index():
    return FileResponse(ROOT/"index.html")


@app.get("/style.css")
def style():
    return FileResponse(ROOT/"style.css")


@app.get("/shop.js")
def script():
    return FileResponse(ROOT/"shop.js", media_type="text/javascript")


@app.get("/api/overview")
def overview():
    return {"profiles": [{"id": n, "name": name, "history": [k for k,_ in history]}
                         for n,(name,history) in enumerate(profiles)]}


class Rating(BaseModel):
    item: str
    stars: int = Field(ge=1,le=5,strict=True)


class Request(BaseModel):
    profile: int = Field(ge=0,lt=len(profiles))
    mode: Literal["hybrid","recent"] = "hybrid"
    ratings: list[Rating] = Field(default_factory=list,max_length=3)


@app.post("/api/picks")
def recommend(query: Request):
    history = profiles[query.profile][1]
    seen = [item for item,_ in history]+[r.item for r in query.ratings]
    if len(seen)>bundle["limit"] or len(set(seen))!=len(seen) or not set(seen)<=catalog.keys():
        raise HTTPException(422,"Choose up to three different products from the collection.")
    positives = history + [(r.item,0) for r in query.ratings if r.stars>=4]
    unit = []
    if positives and query.mode=="hybrid":
        weighted = [(catalog[key]["vector"],2**(-age/bundle["profile_days"])) for key,age in positives]
        mean = [sum(v[j]*w for v,w in weighted) for j in range(len(weighted[0][0]))]
        norm = math.hypot(*mean)
        if norm:
            unit = [x/norm for x in mean]
    ranking = []
    for key,p in catalog.items():
        if key in seen:
            continue
        sim = min(1.,sum(x*y for x,y in zip(unit,p["vector"])))
        match = sim>=bundle["threshold"]
        score = p["trend"]*(1+bundle["strength"]*sim if match else 1)
        ranking.append((score,dict(item=key,title=p["title"],reason=(
            "Similar to your favorites" if match else "Popular with shoppers"))))
    ranking.sort(key=lambda row:-row[0])
    return {"items":[p for _,p in ranking[:10]]}
