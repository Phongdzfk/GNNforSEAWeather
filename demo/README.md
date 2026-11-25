# GraphCast-SEA demo: API, dashboard và chatbot

Bản demo đọc các file dự báo `forecast_<init>.nc` do `wfsea export-forecast` xuất ra (notebook Kaggle `05_export_demo`).
Máy chạy demo **không cần GPU, không cần PyTorch và không cần cache**: mô hình chạy trên Kaggle, demo chỉ phục vụ kết quả.

```
Kaggle 05_export_demo ──► forecast_*.nc ──► demo/data/forecasts/
                                              │
                          FastAPI (demo/app.py) ├─ /api/grid, /api/point, /api/storms ──► dashboard (Leaflet)
                                              └─ /api/chat ──► OpenAI (tool calling) ──► tra cứu lại chính các API trên
```

## Chạy trên máy (Windows PowerShell)

```powershell
cd C:\Users\24hph\GNNforSEAWeather
python -m venv .venv-demo
.\.venv-demo\Scripts\Activate.ps1
pip install -r demo\requirements.txt

copy demo\.env.example demo\.env      # mở demo\.env, điền OPENAI_API_KEY
uvicorn app:app --app-dir demo --port 8000
```

Mở <http://localhost:8000>.

**Chưa có file từ Kaggle?** Tạo dữ liệu giả cùng định dạng để thử giao diện (script dùng code trong `src/`, không cần cài PyTorch):

```powershell
python demo\make_mock.py --out demo\data\forecasts_mock
$env:FORECAST_DIR="demo/data/forecasts_mock"; uvicorn app:app --app-dir demo --port 8000
```

Phiên dự báo giả có chữ **MOCK** trong danh sách; đừng chụp màn hình phiên này cho luận văn.

## Lấy dự báo thật từ Kaggle

1. Đẩy code lên GitHub, tạo notebook từ `kaggle/notebooks/05_export_demo.ipynb`.
2. Gắn input: output `00a`, `00c` và output notebook train có `v3_star_r12/best.pt`. GPU T4, Save & Run All (khoảng 10 phút).
3. Tải `/kaggle/working/forecasts/*.nc`, chép vào `demo/data/forecasts/` (thư mục này không đưa lên Git).

Mặc định notebook xuất 8 lần khởi đầu mới nhất của năm kiểm thử, cộng ba ca bão của chương 6 (Noul, Maysak và ca bão vào từ biên).

## Chatbot

- Model OpenAI đặt trong `OPENAI_MODEL` (file `demo/.env`). Model cần hỗ trợ function calling qua Chat Completions.
- Chatbot không bao giờ tự nghĩ ra số: nó gọi các công cụ `geocode`, `get_point_forecast`, `get_storms`, `list_runs`,
  rồi trích số từ kết quả. Mỗi câu trả lời có mục "Nguồn số liệu" liệt kê các lần tra cứu.
- Khóa API chỉ nằm trong `demo/.env` trên máy; không đưa vào code, notebook hay Git.

## API

| Endpoint | Nội dung |
|---|---|
| `GET /api/runs` | danh sách phiên dự báo (giờ khởi tạo UTC và giờ VN, các hạn) |
| `GET /api/grid?var=t2m_c&lead=24&source=forecast` | một trường trên lưới; `source` = `forecast`, `era5` hoặc `diff` |
| `GET /api/point?lat=21.03&lon=105.85` | chuỗi 0–72 h tại ô lưới gần nhất, kèm sai số điển hình và ERA5 |
| `GET /api/storms?source=forecast` | tâm áp thấp/bão dò từ trường khí áp dự báo (không dùng ERA5) |
| `GET /api/wind?lead=24` | véc-tơ gió thưa để vẽ mũi tên |
| `GET /api/geocode?q=Đà Nẵng` | tọa độ địa danh (danh sách trong `gazetteer.json`) |
| `POST /api/chat` | `{"messages": [...], "init_time": "..."}` → câu trả lời + `trace` |

Biến: `t2m_c` (°C), `wind10_speed` (m/s), `wind10_dir` (hướng gió thổi đến, độ), `tp_mm` (mưa tích lũy 6 giờ trước thời điểm, mm),
`msl_hpa` (hPa), `rh2m` (%). Hạn 0 là trạng thái ERA5 lúc khởi tạo, không phải dự báo.

## Kiểm thử

```powershell
pip install pytest httpx
pytest demo
```

Các test dùng client OpenAI giả, nên không tốn token và không cần khóa.
