from fastapi.testclient import TestClient
from demo.app import app, examples

client = TestClient(app)


def test_profiles():
    profiles = client.get("/api/overview").json()["profiles"]
    assert len(profiles) == len(examples) > 0
    assert len({p["name"] for p in profiles}) == len(profiles)
    for path in ["/","/shop.js","/style.css"]:
        assert client.get(path).status_code == 200
    for n, profile in enumerate(examples, 1):
        assert set(profile) == {"neighbor","favorites","recent"}
        assert len(profile["neighbor"]) <= 1
        for mode in ("recent", "hybrid"):
            response = client.get(f"/api/recommendations/{n}?mode={mode}")
            assert response.status_code == 200
            items = [p["item"] for p in response.json()["items"]]
            assert len(set(items)) == len(items) == 10
            expected = profile["neighbor"]+profile["favorites"] if mode=="hybrid" else profile["recent"]
            assert items == expected
    assert client.get("/api/recommendations/0").status_code == 404
    assert client.get("/api/recommendations/1?mode=x").status_code == 422


if __name__ == "__main__":
    test_profiles()
    print("Passed", len(examples)*2, "lists, static files and invalid requests")
