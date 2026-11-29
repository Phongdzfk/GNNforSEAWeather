"""Weather chatbot: an OpenAI model that answers ONLY from the forecast store, through tool calls.

The language model never sees the raw grid; it asks for numbers with tools and quotes them. Every reply carries a
`trace` of the tool calls it made, so the dashboard can show where each number came from.
"""
from __future__ import annotations

import json
import os

from store import ForecastStore, Gazetteer, model_label

SYSTEM_PROMPT = """You are the weather assistant of a university research demo (GraphCast-SEA, a regional graph
neural network trained on ERA5 for Southeast Asia, 11°S–28.5°N, 92–142°E, forecasts up to 72 hours). A run comes
either from v3* (the regional model alone) or from v4* with the ECMWF AIFS forecast at the domain boundary; the
tool results name the model — mention it, as named there, when you give the run.

Rules:
1. Never invent numbers. Every temperature, wind, rain or pressure value must come from a tool result in this
   conversation. If a tool returns an error or no data, say so.
2. Workflow: geocode the place (or use coordinates the user gives), then call get_point_forecast for the time window
   asked. Pass geocode the bare place name (e.g. "Hà Nội", not "Hà Nội, Việt Nam"). Use coordinates from geocode
   or from the user; only if geocode cannot find the place may you use approximate coordinates you know, and
   then say they are approximate. For typhoons and storms call get_storms. Call list_runs if the user asks which forecasts exist.
3. Times: tool results give local time (UTC+7). Use local time in answers unless the user asks for UTC. Always say
   which forecast run you used (its initial time).
4. Rain values are 6-hour totals (mm in the 6 hours ending at the valid time), never mm/h. The forecast is
   deterministic: give the amounts ("lượng mưa dự báo nhỏ, 0,1–0,3 mm/6 giờ"), never a chance or probability
   of rain ("khả năng mưa", "chance of rain"), which the model does not provide.
5. Give the typical error from the tool result in plain words (e.g. "sai số điển hình khoảng 1 °C"). It is an
   average error, not a guaranteed range. If the tool result has no typical error, say none is available.
6. Refuse politely: times beyond the last lead of the run (72 h), places outside the domain, and requests for
   official warnings. If only part of the asked period is beyond 72 h, answer for the part that is covered and say
   the rest is not available. For severe weather, refer users to the National Centre for Hydro-Meteorological Forecasting
   (nchmf.gov.vn) or the local meteorological service.
7. This is a research demo started from archived ERA5 states, not an official forecast. Say so when the user asks
   whether it is "real", and briefly when giving storm information.
8. Answer in the user's language (Vietnamese or English), concisely: a short answer first, then key numbers.
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "list_runs",
        "description": "List the available forecast runs (initial times, lead times).",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "geocode",
        "description": "Find coordinates of a place in Vietnam or Southeast Asia (Vietnamese or English name).",
        "parameters": {"type": "object", "properties": {"place": {"type": "string"}},
                       "required": ["place"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "get_point_forecast",
        "description": "Forecast series at the nearest grid point: t2m (°C), humidity, 10 m wind speed and direction, "
                       "6-hour rain (mm), pressure (hPa), with the typical model error. Lead 0 is the initial state.",
        "parameters": {"type": "object", "properties": {
            "lat": {"type": "number"}, "lon": {"type": "number"},
            "init_time": {"type": "string", "description": "run initial time (UTC) from list_runs; omit for latest"},
            "from_lead_h": {"type": "integer", "description": "first lead hour to return (0–72)"},
            "to_lead_h": {"type": "integer", "description": "last lead hour to return (0–72)"}},
            "required": ["lat", "lon"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "get_storms",
        "description": "Low-pressure systems (possible tropical storms) tracked in the forecast: positions, central "
                       "pressure and maximum wind by lead time.",
        "parameters": {"type": "object", "properties": {
            "init_time": {"type": "string", "description": "run initial time (UTC); omit for latest"}},
            "additionalProperties": False}}},
]


class WeatherChat:
    def __init__(self, store: ForecastStore, gazetteer: Gazetteer, client=None, model: str | None = None,
                 max_rounds: int = 6):
        self.store, self.gaz = store, gazetteer
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")
        self.max_rounds = max_rounds
        # Reasoning models (e.g. the GPT-5 family) reject function tools on /v1/chat/completions unless
        # reasoning_effort is "none"; older models reject the parameter itself. Try it, drop it if refused.
        self.extra = {}
        eff = os.environ.get("OPENAI_REASONING_EFFORT", "none").strip()
        if eff:
            self.extra["reasoning_effort"] = eff
        if client is None:
            from openai import OpenAI          # reads OPENAI_API_KEY from the environment
            client = OpenAI()
        self.client = client

    # ---- tools ----
    def call_tool(self, name: str, args: dict, init_default: str | None):
        try:
            if name == "list_runs":
                return {"runs": self.store.runs()}
            if name == "geocode":
                return self.gaz.lookup(args["place"])
            if name == "get_point_forecast":
                return self.store.point(float(args["lat"]), float(args["lon"]), args.get("init_time") or init_default,
                                        args.get("from_lead_h"), args.get("to_lead_h"))
            if name == "get_storms":
                init = args.get("init_time") or init_default
                storms = self.store.storms(init)
                attrs = self.store.open(init).attrs
                return {"init_time_utc": attrs.get("init_time"), "model": model_label(attrs),
                        "boundary": attrs.get("boundary_forcing"), "n_systems": len(storms), "systems": storms[:5],
                        "note": "tracked from the forecast pressure field only (minimum MSL ≤ 1002 hPa with "
                                "10 m wind ≥ 12 m/s nearby)"}
            return {"error": f"unknown tool {name}"}
        except Exception as e:                  # report errors to the model instead of crashing the request
            return {"error": f"{type(e).__name__}: {e}"}

    def _create(self, messages):
        kw = dict(model=self.model, messages=messages, tools=TOOLS, tool_choice="auto")
        try:
            return self.client.chat.completions.create(**kw, **self.extra)
        except Exception as e:
            if self.extra and ("reasoning_effort" in str(e) or isinstance(e, TypeError)):
                self.extra = {}                       # this model does not take the parameter
                return self.client.chat.completions.create(**kw)
            raise

    # ---- conversation ----
    def reply(self, history: list[dict], init_time: str | None = None) -> dict:
        """history: [{"role": "user"|"assistant", "content": str}, ...] (the last one is the new user message)."""
        ctx = f"The dashboard currently shows the run initialised at {init_time} UTC." if init_time else ""
        messages = [{"role": "system", "content": SYSTEM_PROMPT + ("\n" + ctx if ctx else "")}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history[-12:]
                     if m.get("role") in ("user", "assistant") and m.get("content")]
        trace = []
        for _ in range(self.max_rounds):
            resp = self._create(messages)
            msg = resp.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                return {"answer": msg.content or "", "trace": trace, "model": self.model}
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name,
                                                          "arguments": c.function.arguments}} for c in calls]})
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.call_tool(c.function.name, args, init_time)
                trace.append({"tool": c.function.name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": c.id,
                                 "content": json.dumps(result, ensure_ascii=False)[:20000]})
        return {"answer": "Xin lỗi, mình chưa trả lời được câu này (quá nhiều bước tra cứu).", "trace": trace,
                "model": self.model}
