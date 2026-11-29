"""GraphCast-SEA demo server: forecast API + web dashboard + chatbot.

Run (from the repository root):
    pip install -r demo/requirements.txt
    cp demo/.env.example demo/.env        # then put your OpenAI key in demo/.env
    uvicorn app:app --app-dir demo --port 8000
    → open http://localhost:8000
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

from store import LAYERS, ForecastStore, Gazetteer  # noqa: E402

FORECAST_DIR = Path(os.environ.get("FORECAST_DIR", HERE / "data" / "forecasts"))
store = ForecastStore(FORECAST_DIR)
gazetteer = Gazetteer()
app = FastAPI(title="GraphCast-SEA demo", version="0.1")


@app.middleware("http")
async def no_cache_for_pages(request, call_next):
    """Always serve the latest index.html/app.js (avoids an old cached script after an update)."""
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        resp.headers["Cache-Control"] = "no-store"
    return resp
_chat = None


def get_chat():
    global _chat
    if _chat is None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise HTTPException(503, "Chatbot chưa được cấu hình: thêm OPENAI_API_KEY vào demo/.env rồi khởi động lại.")
        from chat import WeatherChat
        _chat = WeatherChat(store, gazetteer)
    return _chat


def _wrap(fn):
    try:
        return fn()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))


@app.get("/api/runs")
def runs():
    return _wrap(lambda: {"runs": store.runs(), "layers": LAYERS})


@app.get("/api/grid")
def grid(var: str = "t2m_c", lead: int = 24, init: str | None = None,
         source: str = Query("forecast", pattern="^(forecast|era5|diff)$")):
    return _wrap(lambda: store.grid(var, lead, init, source))


@app.get("/api/wind")
def wind(lead: int = 24, init: str | None = None, step: int = Query(8, ge=2, le=40)):
    return _wrap(lambda: {"vectors": store.wind_vectors(lead, init, step)})


@app.get("/api/point")
def point(lat: float, lon: float, init: str | None = None):
    res = _wrap(lambda: store.point(lat, lon, init, include_truth=True))
    if "error" in res:
        raise HTTPException(400, "Điểm nằm ngoài miền dự báo (11°S–28.5°N, 92–142°E).")
    return res


@app.get("/api/storms")
def storms(init: str | None = None, source: str = Query("forecast", pattern="^(forecast|era5)$")):
    return _wrap(lambda: {"storms": store.storms(init, source)})


@app.get("/api/geocode")
def geocode(q: str):
    return gazetteer.lookup(q)


class ChatRequest(BaseModel):
    messages: list[dict]
    init_time: str | None = None


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.messages or req.messages[-1].get("role") != "user":
        raise HTTPException(400, "the last message must be from the user")
    bot = get_chat()
    try:
        return bot.reply(req.messages, req.init_time)
    except HTTPException:
        raise
    except Exception as e:                       # e.g. wrong model name, invalid key, quota
        raise HTTPException(502, f"Lỗi khi gọi OpenAI: {type(e).__name__}: {e}")


@app.get("/api/health")
def health():
    return {"forecast_dir": str(FORECAST_DIR), "n_runs": len(store.files()),
            "chat_configured": bool(os.environ.get("OPENAI_API_KEY")),
            "model": os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")}


app.mount("/static", StaticFiles(directory=HERE / "web"), name="static")


@app.get("/")
def index():
    # add the file modification time to the script/style URLs, so a browser never keeps an old copy after an update
    html = (HERE / "web" / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "style.css"):
        v = int((HERE / "web" / name).stat().st_mtime)
        html = html.replace(f"/static/{name}", f"/static/{name}?v={v}")
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
