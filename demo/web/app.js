// GraphCast-SEA dashboard: map layers, time slider, point meteogram, storm tracks, chatbot.
const $ = (id) => document.getElementById(id);
const state = { runs: [], layers: {}, init: null, leads: [], leadIdx: 4, layer: "t2m_c", source: "forecast",
  overlay: null, arrows: null, storms: null, chart: null, point: null, history: [], playing: null };

// ---------- colour scales ----------
const SCALES = {
  t2m_c: { min: 5, max: 40, stops: ["#313695", "#4575b4", "#74add1", "#abd9e9", "#e0f3f8", "#ffffbf", "#fee090", "#fdae61", "#f46d43", "#d73027", "#a50026"] },
  wind10_speed: { min: 0, max: 30, stops: ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#41ab5d", "#fed976", "#fd8d3c", "#e31a1c", "#800026"] },
  tp_mm: { min: 0, max: 40, stops: ["#ffffff", "#c7e9c0", "#74c476", "#31a354", "#41b6c4", "#225ea8", "#7a0177", "#c51b8a"], clear: 0.5, pow: 0.5 },
  msl_hpa: { min: 985, max: 1020, stops: ["#7f0000", "#d7301f", "#fc8d59", "#fdd49e", "#fff7ec", "#d0d1e6", "#74a9cf", "#0570b0", "#023858"] },
  rh2m: { min: 20, max: 100, stops: ["#8c510a", "#d8b365", "#f6e8c3", "#c7eae5", "#5ab4ac", "#01665e"] },
};
const DIFF_RANGE = { t2m_c: 4, wind10_speed: 8, tp_mm: 20, msl_hpa: 6, rh2m: 30 };
const DIFF_STOPS = ["#053061", "#2166ac", "#4393c3", "#92c5de", "#f7f7f7", "#f4a582", "#d6604d", "#b2182b", "#67001f"];

function hexToRgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function scaleFor(layer, source) {
  if (source === "diff") { const r = DIFF_RANGE[layer] || 5; return { min: -r, max: r, stops: DIFF_STOPS }; }
  return SCALES[layer];
}
function colour(v, sc) {
  if (v === null || Number.isNaN(v)) return null;
  if (sc.clear !== undefined && v < sc.clear) return null;
  let t = (v - sc.min) / (sc.max - sc.min); t = Math.min(1, Math.max(0, t));
  if (sc.pow) t = Math.pow(t, sc.pow);
  const x = t * (sc.stops.length - 1), i = Math.min(Math.floor(x), sc.stops.length - 2), f = x - i;
  const a = hexToRgb(sc.stops[i]), b = hexToRgb(sc.stops[i + 1]);
  return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f));
}

// ---------- map ----------
const map = L.map("map", { zoomControl: true, worldCopyJump: false, zoomSnap: 0.25 });
map.fitBounds([[-11, 92], [28.5, 142]], { padding: [10, 10] });
// OpenStreetMap standard tiles (no API key); shown in grey so the forecast colours stand out.
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "&copy; OpenStreetMap contributors", maxZoom: 10, className: "basemap" }).addTo(map);
// Coastlines and borders drawn again above the forecast layer, so they stay visible.
map.createPane("outline"); map.getPane("outline").style.zIndex = 450; map.getPane("outline").style.pointerEvents = "none";
fetch("https://cdn.jsdelivr.net/npm/world-atlas@2/countries-50m.json").then((r) => r.json()).then((topo) =>
  import("https://cdn.jsdelivr.net/npm/topojson-client@3/+esm").then((tj) =>
    L.geoJSON(tj.mesh(topo, topo.objects.countries), { pane: "outline", interactive: false,
      style: { color: "#33414f", weight: 0.8, opacity: 0.8 } }).addTo(map))).catch(() => {});
L.rectangle([[-11, 92], [28.5, 142]], { color: "#12355b", weight: 1, fill: false, dashArray: "4 4" }).addTo(map);
let pointMarker = null;

const merc = (lat) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
const imerc = (y) => (360 / Math.PI) * Math.atan(Math.exp(y)) - 90;

function drawGrid(g) {
  const sc = scaleFor(g.var, g.source);
  const dLat = (g.lat_north - g.lat_south) / (g.nlat - 1), dLon = (g.lon_east - g.lon_west) / (g.nlon - 1);
  const north = g.lat_north + dLat / 2, south = g.lat_south - dLat / 2;
  const west = g.lon_west - dLon / 2, east = g.lon_east + dLon / 2;
  const W = g.nlon, H = Math.round(g.nlat * 1.2);
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(W, H);
  const yN = merc(north), yS = merc(south);
  for (let r = 0; r < H; r++) {           // canvas rows are equally spaced in Web Mercator
    const lat = imerc(yN - ((r + 0.5) / H) * (yN - yS));
    const i = Math.min(g.nlat - 1, Math.max(0, Math.round((g.lat_north - lat) / dLat)));
    for (let j = 0; j < W; j++) {
      const c = colour(g.values[i * g.nlon + j], sc), k = (r * W + j) * 4;
      if (c) { img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 165; }
    }
  }
  ctx.putImageData(img, 0, 0);
  const url = cv.toDataURL();
  const bounds = [[south, west], [north, east]];
  if (state.overlay) state.overlay.setUrl(url);
  else state.overlay = L.imageOverlay(url, bounds, { interactive: false }).addTo(map);
  drawLegend(g, sc);
}

function drawLegend(g, sc) {
  const lab = (state.layers[g.var] || {}).label || g.var;
  const src = { forecast: "dự báo", era5: "ERA5", diff: "dự báo − ERA5" }[g.source];
  const grad = sc.stops.map((s, i) => `${s} ${(i / (sc.stops.length - 1)) * 100}%`).join(",");
  const n = 5, ticks = [...Array(n).keys()].map((i) => {
    let t = i / (n - 1); if (sc.pow) t = Math.pow(t, 1 / sc.pow);
    const v = sc.min + t * (sc.max - sc.min); return Math.abs(v) >= 100 ? v.toFixed(0) : +v.toFixed(1);
  });
  $("legend").innerHTML = `<b>${lab}</b> (${g.units}, ${src})<div class="bar" style="background:linear-gradient(90deg,${grad})"></div>
    <div class="ticks">${ticks.map((t) => `<span>${t}</span>`).join("")}</div>
    <div class="muted">min ${g.vmin} · max ${g.vmax}</div>`;
}

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || r.statusText);
  return body;
}

function lead() { return state.leads[state.leadIdx]; }
// query string helper: never sends init=null (the server then uses the latest run)
function qs(obj) { const p = new URLSearchParams(); for (const [k, v] of Object.entries(obj)) if (v !== null && v !== undefined) p.set(k, v); return p.toString(); }

async function refreshMap() {
  if (!state.init) return;
  const q = qs({ var: state.layer, lead: lead(), init: state.init, source: state.source });
  try {
    const g = await getJSON(`/api/grid?${q}`);
    drawGrid(g);
    $("leadLabel").textContent = `${lead() === 0 ? "Ban đầu" : "+" + lead() + " h"} · ${fmtLocal(g.valid_time_local)} (giờ VN)`;
  } catch (e) { $("leadLabel").textContent = e.message; }
  refreshArrows();
  refreshStorms();
}

async function refreshArrows() {
  if (state.arrows) { map.removeLayer(state.arrows); state.arrows = null; }
  if (state.layer !== "wind10_speed" || state.source === "diff") return;
  const step = map.getZoom() >= 7 ? 4 : map.getZoom() >= 6 ? 6 : 10;
  const { vectors } = await getJSON(`/api/wind?${qs({ lead: lead(), init: state.init, step })}`);
  state.arrows = L.layerGroup(vectors.filter((v) => v.u !== null).map((v) => {
    const spd = Math.hypot(v.u, v.v), deg = (Math.atan2(v.u, v.v) * 180) / Math.PI;   // direction the wind blows TO
    const len = 8 + Math.min(spd, 25) * 0.8;
    const html = `<svg width="30" height="30" style="transform:rotate(${deg}deg)"><line x1="15" y1="${15 + len / 2}" x2="15" y2="${15 - len / 2}" stroke="#1d2733" stroke-width="1.4"/><polygon points="15,${15 - len / 2 - 4} 11.5,${15 - len / 2 + 2} 18.5,${15 - len / 2 + 2}" fill="#1d2733"/></svg>`;
    return L.marker([v.lat, v.lon], { icon: L.divIcon({ className: "arrow", html, iconSize: [30, 30], iconAnchor: [15, 15] }), interactive: false });
  })).addTo(map);
}

async function refreshStorms() {
  if (state.storms) { map.removeLayer(state.storms); state.storms = null; }
  if (!$("showStorms").checked) return;
  const grp = L.layerGroup();
  const run = state.runs.find((r) => r.init_time_utc === state.init);
  const sources = run && run.has_era5 ? ["forecast", "era5"] : ["forecast"];   // ERA5 track (grey, dashed) for comparison
  for (const src of sources) {
    let res;
    try { res = await getJSON(`/api/storms?${qs({ init: state.init, source: src })}`); } catch { continue; }
    for (const s of res.storms) {
      const pts = s.points.map((p) => [p.lat, p.lon]);
      L.polyline(pts, { color: src === "era5" ? "#555" : "#b00020", weight: 2.5, dashArray: src === "era5" ? "5 5" : null }).addTo(grp);
      for (const p of s.points) {
        const now = p.lead_h === lead();
        L.circleMarker([p.lat, p.lon], { radius: now ? 7 : 3.5, color: src === "era5" ? "#555" : "#b00020",
          fillOpacity: now ? 0.9 : 0.6, weight: 1 })
          .bindTooltip(`${src === "era5" ? "ERA5" : "Dự báo"} +${p.lead_h} h (${fmtLocal(p.valid_time_local)})<br>
            Tâm ${p.lat.toFixed(1)}°N ${p.lon.toFixed(1)}°E · ${p.msl_hpa} hPa · gió max ${p.max_wind_ms} m/s`).addTo(grp);
      }
    }
  }
  state.storms = grp.addTo(map);
}

function fmtLocal(s) { // "2026-10-21 07:00" → "07:00 21/10"
  const [d, t] = s.split(" "); const [, m, dd] = d.split("-"); return `${t} ${dd}/${m}`;
}

// ---------- point forecast ----------
async function showPoint(lat, lon, name) {
  switchTab("point");
  try {
    const p = await getJSON(`/api/point?${qs({ lat: lat.toFixed(3), lon: lon.toFixed(3), init: state.init })}`);
    state.point = { lat, lon, name };
    if (pointMarker) map.removeLayer(pointMarker);
    pointMarker = L.marker([lat, lon]).addTo(map);
    const gp = p.grid_point;
    const reg = { sea: "biển", plain: "đồng bằng", mountain: "vùng núi" }[gp.region] || "";
    $("pointTitle").textContent = `${name || "Điểm đã chọn"} · ô lưới ${gp.lat.toFixed(2)}°, ${gp.lon.toFixed(2)}°${reg ? " · " + reg : ""}`;
    $("pointHint").textContent = `Phiên khởi tạo ${p.init_time_utc} UTC. Mưa là tổng 6 giờ trước thời điểm hiển thị.`;
    drawMeteogram(p.series);
    drawTable(p.series, p);
  } catch (e) { $("pointHint").textContent = e.message; }
}

function drawMeteogram(rows) {
  const labelsX = rows.map((r) => fmtLocal(r.valid_time_local));
  const hasEra = rows.some((r) => r.era5);
  const ds = [
    { type: "line", label: "Nhiệt độ (°C)", data: rows.map((r) => r.t2m_c), borderColor: "#d73027", yAxisID: "y", tension: .3 },
    { type: "line", label: "Gió (m/s)", data: rows.map((r) => r.wind10_speed_ms), borderColor: "#2171b5", yAxisID: "y2", tension: .3 },
    { type: "bar", label: "Mưa 6 h (mm)", data: rows.map((r) => r.tp_6h_mm), backgroundColor: "rgba(49,163,84,.55)", yAxisID: "y2" },
  ];
  if (hasEra) ds.push({ type: "line", label: "Nhiệt độ ERA5", data: rows.map((r) => r.era5 && r.era5.t2m_c),
    borderColor: "#d73027", borderDash: [4, 4], pointRadius: 0, yAxisID: "y" });
  if (state.chart) state.chart.destroy();
  state.chart = new Chart($("meteogram"), { data: { labels: labelsX, datasets: ds },
    options: { responsive: true, interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { boxWidth: 12, font: { size: 11 } } } },
      scales: { y: { position: "left", title: { display: true, text: "°C" } },
        y2: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "m/s · mm" }, min: 0 },
        x: { ticks: { maxRotation: 0, autoSkip: true, font: { size: 10 } } } } } });
}

function drawTable(rows, p) {
  const h = `<tr><th>Giờ VN</th><th>°C</th><th>Ẩm %</th><th>Gió</th><th>Mưa 6h</th><th>hPa</th><th>Sai số<br>°C</th></tr>`;
  const b = rows.map((r) => `<tr><td class="${r.lead_h === 0 ? "init" : ""}">${fmtLocal(r.valid_time_local)}${r.lead_h === 0 ? " (ban đầu)" : ""}</td>
    <td>${r.t2m_c}</td><td>${r.rh2m_pct}</td><td>${r.wind10_speed_ms} m/s ${r.wind10_from_vi}</td>
    <td>${r.tp_6h_mm}</td><td>${r.msl_hpa}</td><td>${r.typical_error ? r.typical_error.t2m_c : ""}</td></tr>`).join("");
  $("pointTable").innerHTML = `<table>${h}${b}</table><p class="muted">Sai số °C: sai số điển hình của mô hình (RMSE trung bình trên năm kiểm thử 2026, theo vùng), không phải khoảng chắc chắn cho điểm này.${p.grid_point && p.grid_point.in_boundary_band ? " Điểm nằm trong dải biên 2°: giá trị lấy từ dự báo AIFS, không có sai số điển hình." : ""}</p>`;
}

map.on("click", (e) => {
  if (!state.init) { $("pointHint").textContent = "Đang tải danh sách phiên dự báo, thử lại sau vài giây…"; return; }
  showPoint(e.latlng.lat, e.latlng.lng);
});
$("search").addEventListener("submit", async (e) => {
  e.preventDefault();
  const g = await getJSON(`/api/geocode?q=${encodeURIComponent($("q").value)}`);
  if (!g.found) { $("pointHint").textContent = "Không tìm thấy địa danh này."; return; }
  map.setView([g.lat, g.lon], Math.max(map.getZoom(), 6));
  showPoint(g.lat, g.lon, g.name);
});

// ---------- chat ----------
function md(s) {
  const esc = s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return esc.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/^[-•] (.*)$/gm, "• $1").replace(/\n/g, "<br>");
}
function addMsg(cls, html) {
  const d = document.createElement("div"); d.className = `msg ${cls}`; d.innerHTML = html;
  $("messages").appendChild(d); $("messages").scrollTop = 1e9; return d;
}
function traceHtml(trace) {
  if (!trace || !trace.length) return "";
  const items = trace.map((t) => `<li><code>${t.tool}(${Object.entries(t.args).map(([k, v]) => `${k}=${v}`).join(", ")})</code></li>`).join("");
  return `<details><summary>Nguồn số liệu (${trace.length} lần tra cứu)</summary><ul>${items}</ul></details>`;
}
async function sendChat(text) {
  if (!text.trim()) return;
  state.history.push({ role: "user", content: text });
  addMsg("user", md(text));
  const wait = addMsg("bot", "…");
  try {
    const r = await getJSON("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: state.history, init_time: state.init }) });
    wait.innerHTML = md(r.answer) + traceHtml(r.trace);
    state.history.push({ role: "assistant", content: r.answer });
    const pt = (r.trace || []).filter((t) => t.tool === "get_point_forecast" && !t.result.error).pop();
    if (pt) { const name = (r.trace.find((t) => t.tool === "geocode" && t.result.found) || {}).result;
      if (pointMarker) map.removeLayer(pointMarker);
      pointMarker = L.marker([pt.args.lat, pt.args.lon]).addTo(map).bindTooltip(name ? name.name : "").openTooltip(); }
  } catch (e) { wait.className = "msg err"; wait.textContent = e.message; state.history.pop(); }
}
$("chatForm").addEventListener("submit", (e) => { e.preventDefault(); const t = $("chatInput").value; $("chatInput").value = ""; sendChat(t); });
$("chatInput").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("chatForm").requestSubmit(); } });
$("chips").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") sendChat(e.target.textContent); });

// ---------- tabs and controls ----------
function switchTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("hidden", t.id !== `tab-${name}`));
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
$("layer").addEventListener("change", (e) => { state.layer = e.target.value; refreshMap(); });
$("source").addEventListener("change", (e) => { state.source = e.target.value; refreshMap(); });
$("showStorms").addEventListener("change", refreshStorms);
$("lead").addEventListener("input", (e) => { state.leadIdx = +e.target.value; refreshMap(); });
map.on("zoomend", refreshArrows);
$("run").addEventListener("change", (e) => { selectRun(e.target.value); });
$("play").addEventListener("click", () => {
  if (state.playing) { clearInterval(state.playing); state.playing = null; $("play").textContent = "▶"; return; }
  $("play").textContent = "❚❚";
  state.playing = setInterval(() => { state.leadIdx = (state.leadIdx + 1) % state.leads.length; $("lead").value = state.leadIdx; refreshMap(); }, 1200);
});

function selectRun(init) {
  const run = state.runs.find((r) => r.init_time_utc === init);
  state.init = init; state.leads = run.leads_h;
  state.leadIdx = Math.min(state.leadIdx, state.leads.length - 1);
  $("lead").max = state.leads.length - 1; $("lead").value = state.leadIdx;
  $("source").querySelectorAll("option").forEach((o) => { if (o.value !== "forecast") o.disabled = !run.has_era5; });
  if (!run.has_era5) { state.source = "forecast"; $("source").value = "forecast"; }
  refreshMap();
  if (state.point) showPoint(state.point.lat, state.point.lon, state.point.name);
}

async function init() {
  $("leadLabel").textContent = "Đang tải…";
  try {
    const { runs, layers } = await getJSON("/api/runs");
    state.runs = runs; state.layers = layers;
    $("layer").innerHTML = Object.entries(layers).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("");
    $("run").innerHTML = runs.map((r) => `<option value="${r.init_time_utc}">${fmtLocal(r.init_time_local)} (giờ VN) · ${r.model_label === "mock" ? "MOCK" : r.model_label}</option>`).join("");
    if (runs.length) selectRun(runs[0].init_time_utc);
  } catch (e) { $("leadLabel").textContent = "Không tải được danh sách phiên dự báo: " + e.message; }
  getJSON("/api/health").then((h) => {
    $("health").textContent = `${h.n_runs} phiên dự báo · chatbot: ${h.chat_configured ? "đã bật (" + h.model + ")" : "chưa cấu hình OPENAI_API_KEY"}`;
  });
  addMsg("bot", "Xin chào! Mình trả lời về thời tiết 72 giờ tới ở Việt Nam và Đông Nam Á, dùng số liệu của mô hình GraphCast-SEA. Bạn hỏi gì nào?");
}
init();
