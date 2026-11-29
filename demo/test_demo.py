"""Demo tests (run: pytest demo). Builds small forecast files with the export schema, then checks the store,
the storm tracker, the API and the chatbot tool loop with a fake OpenAI client (no network, no key)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
from wfsea.inference.export import SURFACE_FIELDS, forecast_to_dataset  # noqa: E402

CH = [("t2m", None), ("d2m", None), ("u10", None), ("v10", None), ("msl", None), ("tp", None)]


def _write(d: Path, init="2026-10-21T00", storm=(15.0, 125.0), attrs=None):
    lats = np.arange(28.5, -11.01, -0.5); lons = np.arange(92.0, 142.01, 0.5)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    def f(h):
        clat, clon = storm[0] + 0.5 * h / 6, storm[1] - 1.0 * h / 6
        r = np.hypot(LA - clat, LO - clon) + 1e-6
        vt = 30 * (r / 0.8) * np.exp(1 - r / 0.8)
        u, v = -vt * (LA - clat) / r, vt * (LO - clon) / r
        msl = 101000 - 4000 * np.exp(-(r / 2) ** 2)
        x = np.stack([300 - 0.2 * LA, 295 - 0.2 * LA, u, v, msl, 0.01 * np.exp(-r ** 2)], -1)
        return x.reshape(-1, 6)
    fc = np.stack([f(h) for h in range(6, 73, 6)])
    reg = (LO < 110).astype(np.int8).ravel()
    ds = forecast_to_dataset(fc, CH, lats, lons, np.datetime64(init), "v3_star_r12", SURFACE_FIELDS, fc + 0.1, f(0),
                             static2d={"region": reg, "elevation_m": reg * 100.0})
    ds.attrs.update(attrs or {})
    d.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(d / f"forecast_{init.replace('-', '').replace('T', '_')}.nc")


@pytest.fixture()
def store(tmp_path):
    from store import ForecastStore
    _write(tmp_path); _write(tmp_path, "2026-10-20T12")
    return ForecastStore(tmp_path)


def test_runs_and_point(store):
    runs = store.runs()
    assert [r["init_time_utc"] for r in runs] == ["2026-10-21T00:00", "2026-10-20T12:00"]
    assert runs[0]["init_time_local"] == "2026-10-21 07:00" and runs[0]["leads_h"][0] == 0 and runs[0]["has_era5"]
    p = store.point(21.03, 105.85, include_truth=True)
    s = p["series"]
    assert len(s) == 13 and s[0]["kind"] == "initial_state_era5" and "typical_error" not in s[0]
    assert s[4]["lead_h"] == 24 and s[4]["valid_time_local"] == "2026-10-22 07:00"
    assert 0 < s[12]["typical_error"]["t2m_c"] < 3 and s[4]["era5"]["t2m_c"] is not None
    assert p["grid_point"]["region"] == "plain"
    assert store.point(40, 100)["error"] == "outside_domain"
    assert len(store.point(10, 120, from_h=24, to_h=48)["series"]) == 5


def test_grid_and_storms(store):
    g = store.grid("t2m_c", 24)
    assert g["lat_north"] > g["lat_south"] and len(g["values"]) == g["nlat"] * g["nlon"]
    d = store.grid("t2m_c", 24, source="diff")
    assert abs(d["vmax"] + 0.1) < 1e-3                                  # forecast − (forecast + 0.1)
    st = store.storms()
    assert len(st) == 1 and st[0]["n_points"] == 13 and st[0]["min_msl_hpa"] < 980
    p0, p12 = st[0]["points"][0], st[0]["points"][-1]
    assert abs(p0["lat"] - 15) <= 0.5 and abs(p12["lon"] - 113) <= 1.0  # follows the moving vortex


def test_gazetteer():
    from store import Gazetteer
    g = Gazetteer()
    assert g.lookup("Sài Gòn")["name"] == "TP. Hồ Chí Minh"
    assert g.lookup("thành phố Đà Nẵng")["found"] and g.lookup("ha noi")["lat"] == 21.03
    assert not g.lookup("Atlantis")["found"]
    assert g.lookup("Hà Nội, Việt Nam")["name"] == "Hà Nội" and g.lookup("Bangkok, Thailand")["found"]
    assert g.lookup("thành phố Huế")["name"] == "Huế" and g.lookup("Quận 1, TP.HCM")["name"] == "TP. Hồ Chí Minh"


class FakeClient:
    """Mimics openai.OpenAI().chat.completions.create: first asks for tools, then answers."""
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, tools, tool_choice, **extra):
        self.calls.append(messages)
        tc = lambda i, n, a: SimpleNamespace(id=i, type="function", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
        n_tool = sum(m["role"] == "tool" for m in messages)
        if n_tool == 0:
            msg = SimpleNamespace(content=None, tool_calls=[tc("c1", "geocode", {"place": "Hà Nội"})])
        elif n_tool == 1:
            msg = SimpleNamespace(content=None, tool_calls=[tc("c2", "get_point_forecast",
                                                               {"lat": 21.03, "lon": 105.85, "from_lead_h": 18, "to_lead_h": 42})])
        else:
            r = json.loads(messages[-1]["content"])
            msg = SimpleNamespace(content=f"Hà Nội: {r['series'][1]['t2m_c']} °C", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_chat_tool_loop(store):
    from chat import WeatherChat
    from store import Gazetteer
    fake = FakeClient()
    bot = WeatherChat(store, Gazetteer(), client=fake, model="test-model")
    out = bot.reply([{"role": "user", "content": "Ngày mai Hà Nội bao nhiêu độ?"}])
    assert [t["tool"] for t in out["trace"]] == ["geocode", "get_point_forecast"]
    t24 = store.point(21.03, 105.85)["series"][4]["t2m_c"]
    assert out["answer"] == f"Hà Nội: {t24} °C"                       # the number comes from the tool result
    assert fake.calls[0][0]["role"] == "system" and "Never invent numbers" in fake.calls[0][0]["content"]
    assert bot.call_tool("get_point_forecast", {"lat": 50, "lon": 0}, None)["error"] == "outside_domain"
    st = bot.call_tool("get_storms", {}, None)
    assert st["model"] and "n_systems" in st          # the model name reaches the LLM (it guessed "v3*" before)
    assert "error" in bot.call_tool("get_point_forecast", {"lat": 10, "lon": 110, "init_time": "1999"}, None)


def test_api(store, monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    monkeypatch.setattr(appmod, "store", store)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    c = TestClient(appmod.app)
    assert c.get("/api/runs").json()["runs"][0]["init_time_utc"] == "2026-10-21T00:00"
    assert c.get("/api/grid?var=wind10_speed&lead=6").status_code == 200
    assert c.get("/api/grid?var=nope&lead=6").status_code == 404
    assert c.get("/api/point?lat=50&lon=10").status_code == 400
    assert len(c.get("/api/storms").json()["storms"]) == 1
    assert c.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 503
    assert c.get("/").status_code == 200 and c.get("/static/app.js").status_code == 200


def test_typical_error_follows_the_model(tmp_path):
    from store import ForecastStore
    _write(tmp_path, "2026-10-21T00")
    _write(tmp_path, "2026-10-22T00", attrs={"boundary_forcing": "aifs_open forecast in the boundary band",
                                              "model": "v4_star + AIFS boundary"})
    s = ForecastStore(tmp_path)
    labels = {r["init_time_utc"]: r["model_label"] for r in s.runs()}
    assert labels == {"2026-10-22T00:00": "v4* + AIFS boundary", "2026-10-21T00:00": "v3* (no boundary forcing)"}
    e3 = s.point(10, 120, "2026-10-21T00")["series"][12]["typical_error"]["t2m_c"]     # sea, +72 h
    e4 = s.point(10, 120, "2026-10-22T00")["series"][12]["typical_error"]["t2m_c"]
    assert (e3, e4) == (0.8, 0.6)


def test_chat_drops_unsupported_reasoning_effort(store):
    """A model that rejects reasoning_effort gets the request again without it."""
    from chat import WeatherChat
    from store import Gazetteer
    fake = FakeClient()
    orig = fake.create
    def picky(model, messages, tools, tool_choice, **extra):
        if "reasoning_effort" in extra:
            raise ValueError("Unrecognized request argument supplied: reasoning_effort")
        return orig(model, messages, tools, tool_choice)
    fake.chat.completions.create = picky
    bot = WeatherChat(store, Gazetteer(), client=fake, model="old-model")
    assert bot.reply([{"role": "user", "content": "Hà Nội?"}])["answer"].startswith("Hà Nội:")
    assert bot.extra == {}


def test_model_key_and_truth_kept_from_chat(tmp_path):
    """R2-16: unknown model/boundary pairs get no error table; R2-06: the chatbot never sees ERA5 values."""
    from store import ForecastStore, model_key
    from chat import WeatherChat
    from store import Gazetteer
    assert model_key({"model": "v3_star_r12", "boundary_forcing": "none"}) == "v3"
    assert model_key({"model": "v4_star + AIFS boundary", "boundary_forcing": "aifs_open forecast in the boundary band"}) == "v4_aifs"
    assert model_key({"model": "v4_star", "boundary_forcing": "ERA5 of the valid time in the boundary band"}) == "unknown"
    _write(tmp_path, "2026-10-23T00", attrs={"model": "v4_star", "boundary_forcing": "ERA5 of the valid time (upper bound)"})
    s = ForecastStore(tmp_path)
    assert s.runs()[0]["model_label"].endswith("(no error table)")
    pt = s.point(10, 120)
    assert all("typical_error" not in r and "era5" not in r for r in pt["series"])
    assert "era5" in s.point(10, 120, include_truth=True)["series"][3]
    res = WeatherChat(s, Gazetteer(), client=object()).call_tool("get_point_forecast", {"lat": 10, "lon": 120}, None)
    assert '"era5":' not in json.dumps(res)


def test_boundary_band_has_no_typical_error(tmp_path):
    from store import ForecastStore
    _write(tmp_path, "2026-10-22T00", attrs={"boundary_forcing": "aifs_open forecast in the boundary band",
                                              "model": "v4_star + AIFS boundary"})
    s = ForecastStore(tmp_path)
    edge, inner = s.point(-10.5, 120), s.point(10, 120)
    assert edge["grid_point"]["in_boundary_band"] and "typical_error" not in edge["series"][3]
    assert not inner["grid_point"]["in_boundary_band"] and "typical_error" in inner["series"][3]

