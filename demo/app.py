"""Serve the frozen DEC replay without exposing review histories or user identifiers."""
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
bundle = json.loads((ROOT/"picks.json").read_text(encoding="utf8"))
examples = bundle["examples"]
names = ("Maya Omar Zara Adam Noor Sami Hana Ali Leah Zain Iman Rami "
         "Lina Sara Noorain Ray Aya Jude Reem Danyal Alina Maryam Ayaan Safa").split()
app = FastAPI(title="Signal • Electronics")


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
    return {"profiles": [{"id": n, "name": names[n-1]} for n in range(1,len(examples)+1)]}


@app.get("/api/recommendations/{profile}")
def recommend(profile: int, mode: Literal["hybrid", "recent"]="hybrid"):
    if not 1 <= profile <= len(examples):
        raise HTTPException(404, "Unknown demo shopper")
    p = examples[profile-1]
    pools = [(p["recent"], "Popular lately")] if mode == "recent" else [
        (p["neighbor"], "Liked by people who reviewed the same items"),
        (p["favorites"], "Popular lately, with your interests in mind")]
    items = []
    for products, reason in pools:
        for item in products:
            items.append(dict(item=item, title=bundle["titles"][str(item)], reason=reason))
    return dict(items=items)
