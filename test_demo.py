from fastapi.testclient import TestClient
from demo.app import app, profiles

client = TestClient(app)


def picks(profile=0, ratings=None, mode="hybrid"):
    response = client.post("/api/picks",json=dict(profile=profile,ratings=ratings or [],mode=mode))
    assert response.status_code==200
    items = response.json()["items"]
    keys = [r["item"] for r in items]
    assert len(set(keys))==len(keys)==10
    assert not set(keys).intersection(key for key,_ in profiles[profile][1])
    assert all(set(r)=={"item","title","reason"} for r in items)
    return keys


def test_profiles():
    assert len(client.get("/api/overview").json()["profiles"])==len(profiles)
    for path in ("/","/style.css","/shop.js"):
        assert client.get(path).status_code==200
    for j in range(len(profiles)):
        assert (picks(j)==picks(j,mode="recent")) == (j==0)
    for values in [dict(profile=999),dict(profile=0,mode="x"),
                   dict(profile=0,ratings=[dict(item="unknown",stars=5)]),
                   dict(profile=0,ratings=[dict(item="B08XNCHTCY",stars=4)]*2)]:
        assert client.post("/api/picks",json=values).status_code==422


def test_guest():
    key = "B08XNCHTCY"
    def review(n):
        return picks(ratings=[dict(item=key,stars=n)])
    assert review(4)==review(5)!=review(3)
    assert "B0BMXP1S36" in review(5) and "B0BMXP1S36" not in picks()
    rated = picks()[:3]
    assert not set(rated).intersection(picks(ratings=[dict(item=k,stars=1) for k in rated]))


if __name__=="__main__":
    test_profiles()
    test_guest()
    print("Storefront checks passed")
