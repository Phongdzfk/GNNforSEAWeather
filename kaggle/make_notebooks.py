"""Generate the thin Kaggle notebooks in kaggle/notebooks/.

The notebooks contain NO model/data logic — they only clone this repo and call
`wfsea <command>`. Change code in src/, not in Kaggle. Regenerate with:
    python kaggle/make_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent

BOOTSTRAP = r'''# ── Bootstrap: clone the repo, install wfsea ──
# REPO: repo làm việc của nhóm (public → không cần secret). Nếu sau này chuyển sang private:
# chủ repo tạo fine-grained token (Contents: Read-only) → Kaggle Secret GITHUB_TOKEN, bật cho notebook.
import os, subprocess, sys
os.environ["GIT_TERMINAL_PROMPT"] = "0"   # never wait for a username prompt

REPO   = "Phongdzfk/GNNforSEAWeather"  # ← repo làm việc (public); repo của thầy ducnx/WeatherForecast chỉ nhận bản theo mốc
BRANCH = "main"                    # ← nhánh đang thử nghiệm, ví dụ "hieu/geo-edges"
DEST = "/kaggle/tmp/WeatherForecast" if os.path.isdir("/kaggle/tmp") else "/tmp/WeatherForecast"
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")
except Exception:
    token = None                   # repo public: clone không cần token
url = f"https://x-access-token:{token}@github.com/{REPO}.git" if token else f"https://github.com/{REPO}.git"
if not os.path.isdir(DEST):
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, url, DEST], capture_output=True, text=True)
    if r.returncode:
        err = r.stderr.replace(token or "\x00", "***")
        if "could not read Username" in err or "Authentication failed" in err or "not found" in err.lower():
            err += ("\n→ Repo đang private (hoặc sai tên REPO) mà chưa có token hợp lệ. Cách sửa: chủ repo chuyển repo sang "
                    "Public, HOẶC tạo fine-grained token (Contents: Read-only) cho repo này rồi thêm Kaggle Secret "
                    "GITHUB_TOKEN và BẬT nó cho notebook (Add-ons → Secrets → tick vào GITHUB_TOKEN).")
        raise RuntimeError(err)
    subprocess.run(["git", "-C", DEST, "remote", "set-url", "origin", f"https://github.com/{REPO}.git"])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", DEST], check=True)
sys.path.insert(0, os.path.join(DEST, "src"))   # editable install is only seen by NEW processes; this kernel needs the path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zarr>=2.14"], check=False)
os.chdir(DEST)
COMMIT = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
print("wfsea @", REPO, BRANCH, COMMIT)'''

NOTEBOOKS = {
    "00_download_pressure": {
        "title": "00 (dự phòng) · Tải ERA5 pressure levels qua CDS API (submit → fetch)",
        "intro": "Chạy bằng **Save & Run All** (chạy nền tối đa 12 h), Accelerator: None, Internet: On.\n"
                 "Secrets: `url`, `key` (CDS) như notebook cũ. Mỗi notebook một nhóm năm (≈ 6 GB/năm với 7 tầng × 5 biến "
                 "→ tối đa 2–3 năm/notebook để dưới 20 GB output).\n"
                 "Request chỉ gửi **một lần** và lưu ID vào `cds_requests.json`. Nếu hết giờ mà còn tháng chưa xong: tạo "
                 "version mới, gắn output version trước làm input → nó đọc lại ID và tải tiếp, không gửi lại.",
        "cells": [
            "YEARS  = '2015-2016'   # ← mỗi notebook một nhóm năm\n"
            "CONFIG = 'configs/levels7.yaml'",
            "!pip install -q 'cdsapi>=0.7.7'",
            "# Gửi request (request giống hệt đã có trên CDS từ lần chạy trước sẽ được dùng lại, không gửi trùng)\n"
            "!wfsea download-submit --config {CONFIG} --years {YEARS}",
            "# Chờ và tải tối đa 11 h; tháng bị CDS từ chối sẽ tự gửi lại (tối đa 4 lần)\n"
            "!wfsea download-fetch  --config {CONFIG} --years {YEARS} --wait-hours 11",
            "!wfsea raw-index --config {CONFIG} paths.era5_raw_root=/kaggle/working/era5_pressure",
        ],
    },
    "00_download_gcs": {
        "title": "00 · Tải ERA5 pressure levels từ Google ARCO-ERA5 (không xếp hàng, không cần key)",
        "intro": "**Ưu tiên dùng notebook này thay cho `00_download_pressure`.** Đọc thẳng bộ Zarr công khai của Google "
                 "(0.25°, 37 tầng, ERA5 tới 2026-06-30, ERA5T tới gần hiện tại), không có hàng đợi CDS.\n"
                 "Chạy bằng **Save & Run All**, Accelerator: None, **Internet: On**, không cần Secret. "
                 "Mỗi file = 1 tháng (~0,5 GB) → ~6 GB/năm → tối đa 3 năm/notebook (giới hạn 20 GB output).\n"
                 "Tháng nào xong là ghi file luôn; hết 11,3 h thì dừng gọn. Chưa xong: tạo **notebook mới** "
                 "(đừng tạo version mới của notebook cũ — output cũ sẽ bị thay), đặt YEARS = các năm còn thiếu, gắn output "
                 "notebook cũ làm input → ô thứ 3 copy các tháng đã xong của những năm đó, rồi chỉ tải phần còn thiếu.",
        "cells": [
            "YEARS   = '2015-2017'   # ← mỗi notebook một nhóm năm (≤ 3 năm)\n"
            "CONFIG  = 'configs/levels7.yaml'\n"
            "WORKERS = 0             # số chunk tải song song; 0 = tự đo 8/16/32 (~2 phút) rồi chọn nhanh nhất\n"
            "SINGLE  = False         # True = tải SINGLE levels (u10,v10,d2m,t2m,msl,tp 6h,z,lsm) thay vì pressure\n"
            "KIND    = 'single' if SINGLE else 'pressure'\n"
            "FLAGS   = '--single' if SINGLE else ''",
            "!pip install -q 'zarr>=3' gcsfs",
            "# Chạy tiếp phần dở của notebook trước (nếu có gắn làm input): chỉ copy các tháng đã xong\n"
            "# CỦA CÁC NĂM TRONG YEARS (năm khác không copy → không phình output quá 20 GB)\n"
            "import glob, os, re, shutil\n"
            "a, _, b = YEARS.partition('-'); want = set(range(int(a), int(b or a) + 1)) if ',' not in YEARS else set(map(int, YEARS.split(',')))\n"
            "for f in glob.glob(f'/kaggle/input/**/era5_{KIND}_gcs_*.nc', recursive=True):\n"
            "    if '_partial' in f or int(re.search(r'gcs_(\\d{4})-', f).group(1)) not in want: continue\n"
            "    d = f'/kaggle/working/era5_{KIND}/' + f.split('/')[-2]; os.makedirs(d, exist_ok=True)\n"
            "    dst = os.path.join(d, os.path.basename(f))\n"
            "    if not os.path.exists(dst): shutil.copy(f, dst)\n"
            "print(sorted(os.path.basename(p)[-10:-3] for p in glob.glob(f'/kaggle/working/era5_{KIND}/*/*.nc')), '← tháng đã có')",
            "!wfsea download-gcs --config {CONFIG} --years {YEARS} --workers {WORKERS} {FLAGS}",
            "!wfsea raw-index --config {CONFIG} paths.era5_raw_root=/kaggle/working/era5_{KIND}",
        ],
    },
    "00a_stats": {
        "title": "00a · Kiểm kê dữ liệu thô + stats train-only (Phong)",
        "intro": "**Input:** gắn TẤT CẢ notebook/dataset dữ liệu thô ERA5 (single levels + pressure levels) và NASA, mọi năm. "
                 "Code nhận file theo **nội dung** (biến, tầng, thời gian), không theo tên file/thư mục, nên layout của các "
                 "notebook tải cũ (`era5_data/…instant_<tháng>.nc`, `era5_data_pressure/…`, dữ liệu hourly) đều đọc được.\n"
                 "Ô đầu tiên in bảng kiểm kê — xem kỹ có thiếu năm/tầng nào không trước khi tính stats. Accelerator: None.\n"
                 "Stats tính **từng năm** (4 năm song song, lấy mẫu mỗi 5 bước 6 h) và lưu ngay `stats/stats_partial/year_<y>.json`. "
                 "Hết giờ hoặc muốn chia người: notebook khác đặt `STATS_YEARS`, rồi một notebook cuối gắn output của các notebook kia "
                 "làm input và chạy với `STATS_YEARS=''` → chỉ tính năm còn thiếu rồi gộp thành stats cuối.",
        "cells": [
            "CONFIG      = 'configs/levels7.yaml'   # dữ liệu mới 7 tầng; dùng 'configs/kaggle.yaml' cho 14 kênh cũ\n"
            "STATS_YEARS = ''                       # '' = mọi năm train còn thiếu; hoặc ví dụ '2015-2019' để chia người\n"
            "YEARS_ARG   = f'--years {STATS_YEARS}' if STATS_YEARS else ''",
            "!wfsea raw-index --config {CONFIG}",
            "!wfsea stats --config {CONFIG} {YEARS_ARG}",
            "import json, os; f = '/kaggle/working/stats/era5_normalization_stats.json'\n"
            "if not os.path.exists(f): raise SystemExit('chưa đủ năm train — xem log ô trên')\n"
            "s = json.load(open(f))\n"
            "print(s['_meta']); print({k: v for k, v in s.items() if k in ('t2m', 'msl', 'tp', 't_850hpa', 'q_850hpa')})",
        ],
    },
    "00b_cache_train": {
        "title": "00b · Raw → fp16 memmap cache, TRAIN (một phần mỗi notebook)",
        "intro": "Chuẩn hoá bằng stats của 00a, nội suy Tb (box mean) **kèm 4 thống kê dưới lưới** (min, std, tỉ lệ mây < 235 K / < 208 K) cho module fusion vệ tinh, ghi memmap fp16. Với 41 kênh, train được chia "
                 "thành 3 phần (2015–2018, 2019–2022, 2023–2024), mỗi phần ≤ ~17,5 GB → mỗi notebook chạy **một** `PART`.\n"
                 "RAM: đọc theo khối thời gian nhỏ (tự chỉnh theo số kênh), đỉnh ~2 GB. "
                 "**Input:** dữ liệu thô các năm của phần đó + output `00a_stats`. Accelerator: None.",
        "cells": [
            "CONFIG = 'configs/levels7.yaml'\n"
            "PART   = 0                         # 0, 1, 2 — mỗi notebook một phần",
            "!wfsea materialize --config {CONFIG} --split train --part {PART} paths.scratch=/kaggle/working",
            "import json, glob; m = json.load(open(glob.glob('/kaggle/working/train_*/meta.json')[0]))\n"
            "print(m['years'], m['time_start'], '→', m['time_end'], 'T =', m['T'], 'C =', m['C'], '| gaps:', m['gaps'][:5])\n"
            "print('Tb coverage', round(m['tb_coverage'], 4), '| Tb sub-grid:', m.get('tb_subgrid'), '| fp16 rel. RMSE worst:',\n"
            "      sorted(m['fp16_relative_rmse'].items(), key=lambda kv: -kv[1])[:3])",
        ],
    },
    "00c_cache_valtest": {
        "title": "00c · Val/test cache, manifest, climatology, graph (Phong)",
        "intro": "**Input:** dữ liệu thô 2025–2026 + output `00a_stats` + output của TẤT CẢ các phần `00b` "
                 "(cần cho manifest, climatology, diff_stats). Accelerator: None.",
        "cells": [
            "CONFIG = 'configs/levels7.yaml'",

            "# Kiểm tra nhanh các cache đã có (3 phần 00b gắn làm input; chạy lại ô này ở cuối để xem cả val/test)\n"
            "import json, glob\n"
            "def review():\n"
            "    for f in sorted(glob.glob('/kaggle/input/**/meta.json', recursive=True) + glob.glob('/kaggle/working/*/meta.json')):\n"
            "        m = json.load(open(f)); nan = {k: v for k, v in m.get('nan_count', {}).items() if v}\n"
            "        worst = sorted(m.get('fp16_relative_rmse', {}).items(), key=lambda kv: -kv[1])[:2]\n"
            "        print(f\"{f.split('/')[-2]:28s} T={m['T']:5d} C={m['C']} {m['time_start'][:13]}→{m['time_end'][:13]} \"\n"
            "              f\"gaps={len(m['gaps'])} Tb={m['tb_coverage']:.3f} sub={bool(m.get('tb_subgrid'))} \"\n"
            "              f\"NaN→0: {sum(nan.values())} {dict(list(nan.items())[:3])} fp16 worst {worst}\")\n"
            "review()",            "!wfsea materialize --config {CONFIG} --split val paths.scratch=/kaggle/working",
            "!wfsea materialize --config {CONFIG} --split test paths.scratch=/kaggle/working",
            "!wfsea manifest --config {CONFIG} paths.scratch=/kaggle/working",
            "!wfsea climatology --config {CONFIG} paths.scratch=/kaggle/working",
            "!wfsea graph --config {CONFIG} paths.scratch=/kaggle/working",
            "review()\n"
            "import json; m = json.load(open('/kaggle/working/data_manifest.json'))\n"
            "for s, e in m['splits'].items():\n"
            "    print(s, e['time_start'], '→', e['time_end'], 'valid', e['n_valid_samples'], 'gaps', e['gaps'][:3])\n"
            "print('overlap between splits:', m['split_overlap'] or 'none')",
        ],
    },
    "01_train_graphcast": {
        "title": "01 · Train (GNN) — đổi CONFIG để chạy run khác",
        "intro": "Accelerator: **GPU T4 ×2**. **Input:** output của `00a` (stats), 3 notebook `00b` (cache train), `00c` (val/test + climatology + diff_stats) + output của run trước nếu fine-tune/resume. B0 (`kaggle.yaml`, 14 kênh) tự đọc 14 kênh từ cache 41 kênh — không dựng cache mới.\n"
                 "Danh sách run và người chạy: `project/RUN_PLAN.md`.",
        "cells": [
            "CONFIG = 'configs/v2.yaml'      # B0: kaggle.yaml (14 kênh, kiến trúc cũ) · 41 kênh: v2 · v2_wide · v2_wider · v3_* · v4_boundary\n"
            "EXTRA  = ''                     # ghi đè, ví dụ: 'run_name=abl_no_time features.time=false train.epochs=15'\n"
            "RESUME = ''                     # phiên trước hết 12 h? điền '<run_name>/last.pt' và gắn output phiên trước",
            "!nvidia-smi --query-gpu=name,memory.total --format=csv",
            "# Smoke 5 bước (~2–5 phút) để chắc môi trường và dữ liệu ổn trước khi chạy dài\n"
            "!wfsea train --config {CONFIG} {EXTRA} run_name=smoke train.epochs=1 train.max_steps_per_epoch=5",
            "from wfsea.config import load_config\n"
            "RUN = load_config(CONFIG, EXTRA.split())['run_name']\n"
            "RESUME = globals().get('RESUME', '')       # may be missing if the first cell was edited\n"
            "res = f'train.resume={RESUME}' if RESUME else ''\n"
            "print('RUN =', RUN)\n"
            "!wfsea train --config {CONFIG} {EXTRA} {res}",
            "import json; h = json.load(open(f'/kaggle/working/{RUN}/history.json'))\n"
            "print('best val', h['best_val'], '| persistence', h['persistence_val'], '| params', h['n_params'],\n"
            "      '| VRAM GB', h.get('max_vram_gb'), '| epochs', len(h['val_loss']), '| s/epoch', h['epoch_sec'][-1])",
        ],
    },
    "02_train_unet": {
        "title": "02 · Train U-Net baseline",
        "intro": "Cùng dữ liệu, cùng đầu vào và loss với v2 — chỉ thay lõi GNN bằng U-Net (so sánh công bằng). GPU T4 ×2.",
        "cells": [
            "!wfsea train --config configs/v2.yaml model.name=unet run_name=unet_v2 train.batch_size=8",
        ],
    },
    "03_evaluate": {
        "title": "03 · Evaluate 30 starts × 72 h",
        "intro": "Input: 3 dataset dữ liệu + output của run cần đánh giá. GPU T4 ×1 là đủ (~1 h/checkpoint).\n"
                 "**Chọn mô hình/ablation trên `val` (2025); chỉ chạy `test` (2026) cho bản cuối** — tránh chọn theo tập test.",
        "cells": [
            "CKPT   = 'v2/best.pt'            # <run_name>/best.pt, tìm trong /kaggle/input\n"
            "SPLIT  = 'val'                   # 'val' khi so sánh/chọn; 'test' cho số liệu luận văn\n"
            "CONFIG = 'configs/kaggle.yaml'   # checkpoint cũ của đồ án môn học: 'configs/legacy_2020.yaml'\n"
            "EXTRA  = ''                      # checkpoint cũ: '--legacy-levels 500,850' nếu Zarr cũ xếp tầng 500 trước",
            "!wfsea evaluate --config {CONFIG} --ckpt {CKPT} {EXTRA} eval.split={SPLIT} eval.tb_policy=persist paths.scratch=/kaggle/tmp/c",
            "import pandas as pd, glob\n"
            "for f in sorted(glob.glob('/kaggle/working/*/eval_*/summary_rmse.csv')):\n"
            "    print(f); display(pd.read_csv(f).query(\"channel in ['t2m','u10','v10','msl','z500','q850','tp']\")"
            "[['model','channel','24','48','72']])",
            "# ĐÁNH GIÁ CUỐI trên TEST 2026 (chạy đúng 1 lần, khi đã chốt model cuối). Cần Internet: On.\n"
            "# Thêm benchmark ECMWF (AIFS = AI của ECMWF, IFS control = mô hình số trị) trên cùng các lần khởi đầu.\n"
            "# !pip install -q \"dynamical-catalog>=0.8.0\"\n"
            "# !wfsea evaluate --config configs/v2.yaml --ckpt v4_star/best.pt eval.split=test eval.n_starts=120 \"eval.external=[aifs,ifs_control]\" paths.scratch=/kaggle/tmp/c\n"
            "# Các model còn lại: cùng lệnh, bỏ eval.external (cùng danh sách khởi đầu → so cặp được).\n"
            "# Bảng cho luận văn: !python scripts/analyze_eval.py /kaggle/working /kaggle/working/tables --runs v4_star v3_star v2_star v2 graphcast_baseline unet_v2",
            "# Chỉ cho bản cuối: đối chiếu với cách đánh giá cũ (dùng vệ tinh tương lai) và xuất dự báo\n"
            "# !wfsea evaluate --config {CONFIG} --ckpt {CKPT} {EXTRA} eval.split=test eval.tb_policy=oracle paths.scratch=/kaggle/tmp/c\n"
            "# !wfsea export-forecast --config {CONFIG} --ckpt {CKPT} {EXTRA} --split test paths.scratch=/kaggle/tmp/c",
        ],
    },
    "04_figures": {
        "title": "04 · Hình cho luận văn (chương 6)",
        "intro": "GPU T4 ×1, Internet: Off, khoảng 1 giờ 45 phút. Mọi hình vẽ bằng code từ dữ liệu thật — không vẽ tay.\n"
                 "**Input cần gắn:**\n"
                 "1. Dữ liệu: output `00a` (stats) và `00c` (cache val/test + climatology).\n"
                 "2. Checkpoint (output notebook train): `v3_star_r12` (model chính); `graphcast_baseline`, `v2` (chỉ phiên resume), "
                 "`v2_wide`, `v2_wider` (cho đường scaling).\n"
                 "3. Kết quả test: output notebook đánh giá test (bản chạy lại sau khi sửa lỗi static). "
                 "Script tự tìm theo năm của lần khởi đầu: 2026 = test, 2025 = val. **Không gắn output lần test đầu tiên (bị lỗi static).**\n"
                 "Mọi input gắn qua **+ Add Input → Notebooks**, không cần upload.\n\n"
                 "Kết quả: `/kaggle/working/figures/` (8 hình từ bảng số) và `/kaggle/working/v3_star_r12/maps/` (bản đồ RMSE + mỗi case study 2 hình).",
        "cells": [
            "CKPT  = 'v3_star_r12/best.pt'   # model chính\n"
            "LABEL = 'v3*'\n"
            "# Case study (giờ khởi đầu UTC, cách nhau bằng dấu phẩy; 'auto' = lần khởi đầu có gió 10 m ERA5 mạnh nhất ở +48 h):\n"
            "#  - bão Noul (Kiyapo): đổ bộ Calayan, Philippines 24/7 06:10 UTC; Huidong, Quảng Đông 25/7 19:50 UTC\n"
            "#  - bão Maysak (Henry): đổ bộ Lăng Thủy, Hải Nam 3/7 10:20 UTC; Móng Cái, Quảng Ninh 4/7 12:30 UTC\n"
            "#  (nguồn: Wikipedia, 2026 Pacific typhoon season)\n"
            "CASE  = '2026-07-23T00,2026-07-02T00,auto'",
            "# 1) Bản đồ RMSE theo điểm lưới (60 lần khởi đầu) + các case study bão (~10 phút)\n"
            "case = f'eval.maps_case={CASE}' if CASE else ''\n"
            "!wfsea maps --config configs/v2.yaml --ckpt {CKPT} eval.split=test eval.tb_policy=mask \"eval.maps_label={LABEL}\" {case} paths.scratch=/kaggle/tmp/c",
            "# 2) Đường scaling: đánh giá B0, v2, S1 (v2_wide), S2 (v2_wider) trên val — cùng 120 lần khởi đầu, chưa rollout (~20 phút/model)\n"
            "V = 'eval.split=val eval.n_starts=120 eval.tb_policy=persist paths.scratch=/kaggle/tmp/c'\n"
            "!wfsea evaluate --config configs/kaggle.yaml --ckpt graphcast_baseline/best.pt {V}\n"
            "for ck in ['v2', 'v2_wide', 'v2_wider']:\n"
            "    !wfsea evaluate --config configs/v2.yaml --ckpt {ck}/best.pt {V}",
            "# 3) Các hình từ kết quả đánh giá (CPU, ~1 phút)\n"
            "!python scripts/make_figures.py --out /kaggle/working/figures",
            "from IPython.display import Image, display\n"
            "import glob\n"
            "for f in sorted(glob.glob('/kaggle/working/figures/fig_*.png')) + sorted(glob.glob('/kaggle/working/*/maps/fig_*.png')):\n"
            "    print(f); display(Image(f, width=900))\n"
            "import json\nfor c in json.load(open(glob.glob('/kaggle/working/*/maps/case.json')[0])):\n    print(c['start'], c['how'], [round(t['err_km']) for t in c['track']])",
        ],
    },
    "05_export_demo": {
        "title": "05 · Xuất dự báo cho demo (dashboard + chatbot)",
        "intro": "GPU T4 ×1, khoảng 15–25 phút. Xuất file `forecast_<init>.nc` (đơn vị vật lý, chỉ các trường bề mặt, "
                 "kèm ERA5 cùng thời điểm để so sánh) cho thư mục `demo/data/forecasts`.\n"
                 "**MODEL = 'v4_aifs'** (mặc định, model tốt nhất dùng được thật): v4* với dải biên lấy từ dự báo AIFS → "
                 "**cần Internet: On**; input: `00a`, `00c` và output train có `v4_star/best.pt`.\n"
                 "**MODEL = 'v3'**: v3* không có biên (Internet không cần); input: `00a`, `00c` và output train có `v3_star_r12/best.pt`.\n\n"
                 "Kết quả: `/kaggle/working/forecasts/*.nc` (mỗi file khoảng 20 MB). Tải về máy (Output → Download) rồi chép vào "
                 "`demo/data/forecasts/` trong repo (xóa các file cũ của model kia nếu chỉ muốn hiện một model); thư mục này không đưa lên Git.",
        "cells": [
            "MODEL  = 'v4_aifs'   # 'v4_aifs' hoặc 'v3'\n"
            "# Các lần khởi đầu (UTC): 'lastN' = N lần khởi đầu mới nhất còn đủ 72 h dữ liệu; thêm ngày giờ cụ thể, cách nhau bằng dấu phẩy.\n"
            "#  - 2026-07-23T00: bão Noul;  2026-07-02T00: bão Maysak;  2026-08-21T18: bão vào từ biên phía đông\n"
            "STARTS = 'last8,2026-07-23T00,2026-07-02T00,2026-08-21T18'\n"
            "if MODEL == 'v4_aifs':\n"
            "    !pip install -q eccodes\n"
            "    CKPT, EXTRA = 'v4_star/best.pt', 'eval.boundary_source=aifs_open eval.boundary_cache=/kaggle/tmp/aifs_open'\n"
            "else:\n"
            "    CKPT, EXTRA = 'v3_star_r12/best.pt', ''",
            "!wfsea export-forecast --config configs/v2.yaml --ckpt {CKPT} --split test --start {STARTS} "
            "--fields surface --with-truth --forecast-dir /kaggle/working/forecasts eval.tb_policy=mask paths.scratch=/kaggle/tmp/c {EXTRA}",
            "import glob, os, xarray as xr\n"
            "for f in sorted(glob.glob('/kaggle/working/forecasts/*.nc')):\n"
            "    ds = xr.open_dataset(f)\n"
            "    print(os.path.basename(f), f'{os.path.getsize(f)/1e6:.1f} MB', ds.attrs['init_time'], ds.attrs['model'], '|', ds.attrs.get('boundary_forcing'))",
        ],
    },
    "06_boundary_aifs": {
        "title": "06 · v4* với biên thật từ dự báo AIFS (ECMWF Open Data)",
        "intro": "**GPU T4 ×1, Internet: On** (bắt buộc), khoảng 2–4 giờ (phần lớn là tải dữ liệu).\n"
                 "v4* được huấn luyện với dải biên 2° lấy từ ERA5 tương lai (không có khi dự báo thật). Notebook này thay dải biên "
                 "bằng **dự báo AIFS Single** (có thật ở mọi thời điểm khởi tạo) để đo phần cải thiện dùng được trong thực tế.\n"
                 "**Input cần gắn:** output `00a` (stats), `00c` (cache val/test + climatology) và output notebook train có `v4_star/best.pt`.\n\n"
                 "Kết quả: `/kaggle/working/v4_star/eval_mask_bnd-aifs/` (gửi thư mục này) và cache AIFS `/kaggle/working/aifs_open/` (~4 GB, không cần tải về).",
        "cells": [
            "!pip install -q eccodes\n"
            "CKPT     = 'v4_star/best.pt'\n"
            "N_STARTS = 120     # cùng 120 lần khởi đầu như các đánh giá test khác (giảm còn 60 nếu tải quá chậm)\n"
            "AIFS_DIR = '/kaggle/working/aifs_open'\n"
            "COMMON   = f'eval.split=test eval.n_starts={N_STARTS} eval.boundary_cache={AIFS_DIR} eval.fetch_workers=3 paths.scratch=/kaggle/tmp/c'",
            "# 1) Thử 1 lần khởi đầu trước (khoảng 1 phút): kiểm tra tải được, đủ kênh và giá trị hợp lý so với ERA5.\n"
            "import numpy as np, time, glob\n"
            "from wfsea.config import load_config\n"
            "from wfsea.data.memmap import open_cache\n"
            "from wfsea.cli import _ensure_cache\n"
            "from wfsea.data.stats import load_stats\n"
            "from wfsea.evaluation.opendata import AifsOpenData, coverage\n"
            "cfg = load_config('configs/v2.yaml', ['paths.scratch=/kaggle/tmp/c'])\n"
            "cache = open_cache(_ensure_cache(cfg, 'test', build=False))\n"
            "src = AifsOpenData(cache.lats, cache.lons, cache.channels, AIFS_DIR)\n"
            "t0 = int(cache.valid_starts(n_future=12)[len(cache.valid_starts(n_future=12)) // 2])\n"
            "tic = time.time(); a = src(cache.times[t0], 12); print(f'tải + giải mã: {time.time()-tic:.0f} s')\n"
            "cov = coverage(a, cache.channels); print('kênh thiếu:', {k: v for k, v in cov.items() if v < 0.999} or 'không có')\n"
            "from wfsea.data.stats import load_stats\n"
            "from wfsea.cli import _stats_dir\n"
            "stats = load_stats(_stats_dir(cfg))\n"
            "truth = stats.denorm(np.asarray(cache.mm['state'][t0 + 1], np.float32), cache.channels)\n"
            "names = [v if l is None else f'{v}{l}' for v, l in cache.channels]\n"
            "for n in ['t2m', 'u10', 'msl', 'z500', 't850', 'q850', 'tp']:\n"
            "    i = names.index(n); print(f'{n:5s} AIFS+6h − ERA5: RMSE = {np.sqrt(np.nanmean((a[0, :, i] - truth[:, i])**2)):.4g}')",
            "# 2) Tải AIFS cho tất cả lần khởi đầu (song song 4 luồng; chạy lại được, file đã có sẽ bỏ qua)\n"
            "!wfsea fetch-boundary --config configs/v2.yaml {COMMON}",
            "# 3) Đánh giá v4* với dải biên AIFS (chấm trên nội miền như v4* gốc); kèm luôn AIFS đầy đủ 41 kênh để so sánh\n"
            "!wfsea evaluate --config configs/v2.yaml --ckpt {CKPT} eval.tb_policy=mask eval.boundary_source=aifs_open \"eval.external=[aifs_open]\" {COMMON}",
            "import pandas as pd\n"
            "d = pd.read_csv('/kaggle/working/v4_star/eval_mask_bnd-aifs/summary_rmse.csv')\n"
            "display(d.query(\"channel in ['t2m','u10','v10','msl','z500']\")[['model','channel','24','48','72']])\n"
            "print(open('/kaggle/working/v4_star/eval_mask_bnd-aifs/eval_config.json').read())",
        ],
    },
    "07_fig_satellite": {
        "title": "07 · Số liệu cho hình vệ tinh: ảnh MERGIR gốc, Tb trên ô 0.25° và ERA5 cùng thời điểm",
        "intro": "**Accelerator: None** (chỉ CPU), Internet không cần, khoảng 5 phút.\n"
                 "**Input cần gắn:** output `00a` (stats), `00c` (cache test 2026) và dataset/notebook chứa file MERGIR năm 2026 "
                 "(`merg_2026*.nc4`, cùng input đã dùng khi chạy `00c`).\n\n"
                 "Kết quả: `/kaggle/working/fig_satellite.npz` (khoảng 2–3 MB). Tải file này về và gửi lại.",
        "cells": [
            "WHEN = '2026-07-23T00'          # bão Noul trên biển phía đông Philippines\n"
            "BOX  = (8.0, 26.0, 112.0, 135.0) # lat_min, lat_max, lon_min, lon_max",
            "import numpy as np, xarray as xr\n"
            "from wfsea.config import load_config\n"
            "from wfsea.cli import _ensure_cache, _stats_dir\n"
            "from wfsea.data.memmap import open_cache\n"
            "from wfsea.data.stats import load_stats\n"
            "from wfsea.data.preprocess import nasa_files, regrid_tb\n"
            "cfg = load_config('configs/v2.yaml', ['paths.scratch=/kaggle/tmp/c'])\n"
            "cache = open_cache(_ensure_cache(cfg, 'test', build=False))\n"
            "stats = load_stats(_stats_dir(cfg))\n"
            "t = int(np.argmin(np.abs(cache.times - np.datetime64(WHEN))))\n"
            "print('cache time', cache.times[t], '| tb_subgrid', cache.tb_subgrid)",
            "# 1) Ảnh MERGIR gốc (~4 km) tại đúng thời điểm (lát :00 của file)\n"
            "tag = WHEN.replace('-', '').replace('T', '')[:10]\n"
            "f = [p for p in nasa_files(cfg['paths'].get('nasa_raw_root'), 2026) if f'merg_{tag}' in p][0]; print(f)\n"
            "ds = xr.open_dataset(f, engine='h5netcdf')\n"
            "tb = ds['Tb' if 'Tb' in ds else 'IR']\n"
            "if 'time' in tb.dims:\n"
            "    tb = tb.sel(time=tb.time.dt.minute == 0).isel(time=0)\n"
            "la0, la1, lo0, lo1 = BOX\n"
            "lat_desc = bool(tb.lat[0] > tb.lat[-1])\n"
            "raw = tb.sel(lat=slice(la1, la0) if lat_desc else slice(la0, la1), lon=slice(lo0, lo1)).load()\n"
            "print('raw', raw.shape, float(raw.min()), float(raw.max()))",
            "# 2) Cùng hàm gộp ô của pipeline (box mean + 4 thống kê dưới ô) trên lưới 0.25° của mô hình\n"
            "glat = cache.lats[(cache.lats >= la0) & (cache.lats <= la1)]\n"
            "glon = cache.lons[(cache.lons >= lo0) & (cache.lons <= lo1)]\n"
            "cell = regrid_tb(raw.drop_vars('time', errors='ignore').expand_dims(time=[np.datetime64(WHEN)]), glat, glon, 'box_mean', subgrid=True)\n"
            "cell = cell.isel(time=0) if 'time' in cell.dims else cell\n"
            "print({k: (float(np.nanmin(cell[k])), float(np.nanmax(cell[k]))) for k in cell.data_vars})",
            "# 3) ERA5 cùng thời điểm từ cache (đổi về đơn vị vật lý) và mask Tb mà mô hình nhận\n"
            "names = [v if l is None else f'{v}{l}' for v, l in cache.channels]\n"
            "st = stats.denorm(np.asarray(cache.mm['state'][t], np.float32), cache.channels).reshape(len(cache.lats), len(cache.lons), -1)\n"
            "ii = np.where((cache.lats >= la0) & (cache.lats <= la1))[0]; jj = np.where((cache.lons >= lo0) & (cache.lons <= lo1))[0]\n"
            "sub = st[np.ix_(ii, jj)]\n"
            "mask = np.asarray(cache.mm['tbmask'][t]).reshape(len(cache.lats), len(cache.lons))[np.ix_(ii, jj)]\n"
            "out = dict(when=WHEN, raw_tb=raw.values.astype(np.float32), raw_lat=raw.lat.values, raw_lon=raw.lon.values,\n"
            "           lat=glat, lon=glon, tb_mean=cell['Tb'].values, tb_min=cell['Tb_min'].values, tb_std=cell['Tb_std'].values,\n"
            "           tb_f235=cell['Tb_f235'].values, tb_f208=cell['Tb_f208'].values, tb_mask_model=mask,\n"
            "           msl=sub[..., names.index('msl')], u10=sub[..., names.index('u10')], v10=sub[..., names.index('v10')],\n"
            "           t2m=sub[..., names.index('t2m')], tp=sub[..., names.index('tp')])\n"
            "np.savez_compressed('/kaggle/working/fig_satellite.npz', **out)\n"
            "import os; print({k: np.shape(v) for k, v in out.items()}, os.path.getsize('/kaggle/working/fig_satellite.npz') / 1e6, 'MB')",
        ],
    },
    "08_aiwp_download": {
        "title": "08 · Tải dự báo GraphCast, Pangu-Weather, FourCastNet, Aurora (kho AIWP của NOAA) cho các lần khởi đầu năm test",
        "intro": "**Accelerator: None (CPU), Internet: On** (bắt buộc). **Input cần gắn:** không cần.\n"
                 "NOAA chạy sẵn 3 mô hình AI này 2 lần/ngày (00 và 12 UTC) từ phân tích IFS và lưu công khai trên AWS "
                 "(`s3://noaa-oar-mlwp-data`). Notebook chỉ đọc file từ xa, cắt miền Đông Nam Á và 12 bước đầu (72 h), "
                 "rồi lưu mỗi lần khởi đầu thành 1 file nhỏ. Chỉ có 60/120 lần khởi đầu test (00/12 UTC).\n"
                 "**Chạy ô 3 trước** (xem cấu trúc 1 file) và gửi output; ổn thì chạy ô 4. Chạy lại được: file đã có thì bỏ qua.\n\n"
                 "Kết quả: `/kaggle/working/aiwp_graphcast/`, `aiwp_pangu/`, `aiwp_fourcastnet/`, `aiwp_aurora/` (mỗi thư mục ≤60 file `<YYYYMMDDHH>.npz`).",
        "cells": [
            "!pip install -q s3fs h5netcdf h5py xarray\n"
            "import json, time, glob, shutil\n"
            "from pathlib import Path\n"
            "import numpy as np, pandas as pd, xarray as xr, s3fs\n"
            "from wfsea.config import load_config\n"
            "from wfsea.constants import channel_name, make_channels\n"
            "from wfsea.evaluation.aiwp import BUCKET, MODELS, CachedForecast, describe, find_file, pack_aiwp\n"
            "fs = s3fs.S3FileSystem(anon=True)\n"
            "d = load_config('configs/v2.yaml')['data']\n"
            "CHANNELS = [channel_name(v, l) for v, l in make_channels(d['surface_vars'], d['pressure_vars'], d['pressure_levels'])]\n"
            "STARTS = [s for s in json.load(open('kaggle/data/test_starts_2026.json')) if s[11:13] in ('00', '12')]\n"
            "print(len(STARTS), 'lần khởi đầu 00/12 UTC |', len(CHANNELS), 'kênh')\n"
            "print('thư mục trong kho:', [p.split('/')[-1] for p in fs.ls(BUCKET) if p.split('/')[-1].endswith('_IFS')])",
            "# 3) Xem cấu trúc 1 file của mỗi mô hình (gửi output này cho Claude trước khi chạy ô 4)\n"
            "def open_remote(key):\n"
            "    return xr.open_dataset(fs.open(key, block_size=2**24), engine='h5netcdf')\n"
            "for name, code in MODELS.items():\n"
            "    key = next((k for k in (find_file(fs, code, s) for s in STARTS) if k), None)   # first start the archive has\n"
            "    t0 = time.time()\n"
            "    print('==', name, key, f'{fs.size(key) / 1e9:.2f} GB' if key else '')\n"
            "    if key:\n"
            "        ds = open_remote(key); print(describe(ds))\n"
            "        p = pack_aiwp(ds, CHANNELS)\n"
            "        for ch in ['t2m', 'u10', 'msl', 'z500', 'q850', 'tp']:\n"
            "            a = p['member0'][:, CHANNELS.index(ch)]\n"
            "            print(f'   {ch:5s} +6h mean {np.nanmean(a[0]) if np.isfinite(a).any() else np.nan:12.4f}  NaN {np.isnan(a).mean():.0%}')\n"
            "        print(f'   đọc + cắt 1 file: {time.time() - t0:.0f} s')\n"
            "print({n: sum(find_file(fs, c, s) is not None for s in STARTS) for n, c in MODELS.items()}, 'trên', len(STARTS), 'lần khởi đầu')",
            "# 4) Tải hết: 6 luồng song song (đọc S3 là việc chờ mạng), dừng an toàn sau 11 giờ; chạy lại thì bỏ qua file đã có\n"
            "from concurrent.futures import ThreadPoolExecutor, as_completed\n"
            "WORKERS, BUDGET_H = 6, 11.0\n"
            "t_all = time.time(); missing = {}; jobs = []\n"
            "for name, code in MODELS.items():\n"
            "    out = Path('/kaggle/working') / name; out.mkdir(exist_ok=True)\n"
            "    for f in glob.glob(f'/kaggle/input/**/{name}/*.npz', recursive=True):   # tiếp tục từ lần chạy trước\n"
            "        if not (out / Path(f).name).exists(): shutil.copy(f, out)\n"
            "    for s in STARTS:\n"
            "        f = out / f'{CachedForecast.key(s)}.npz'\n"
            "        if f.exists(): continue\n"
            "        key = find_file(fs, code, s)\n"
            "        if key is None: missing.setdefault(name, []).append(s[:13])\n"
            "        else: jobs.append((name, s, key, f))\n"
            "print(len(jobs), 'file cần tải; thiếu trong kho:', {k: len(v) for k, v in missing.items()})\n"
            "def one(job):\n"
            "    name, s, key, f = job\n"
            "    if (time.time() - t_all) / 3600 > BUDGET_H: return name, s, 'bỏ qua (hết giờ)'\n"
            "    t0 = time.time()\n"
            "    fs_ = s3fs.S3FileSystem(anon=True)\n"
            "    with xr.open_dataset(fs_.open(key, block_size=2**24), engine='h5netcdf') as ds:\n"
            "        p = pack_aiwp(ds, CHANNELS)\n"
            "    np.savez_compressed(f, init=s, **p)\n"
            "    return name, s, f'{time.time() - t0:.0f}s'\n"
            "with ThreadPoolExecutor(WORKERS) as ex:\n"
            "    futs = [ex.submit(one, j) for j in jobs]\n"
            "    for k, fu in enumerate(as_completed(futs), 1):\n"
            "        try: name, s, msg = fu.result()\n"
            "        except Exception as e: print('  lỗi', type(e).__name__, e, flush=True); continue\n"
            "        print(f'[{k}/{len(jobs)}] {name} {s[:13]} {msg}  ({(time.time() - t_all) / 60:.0f} phút)', flush=True)\n"
            "print({n: len(list((Path('/kaggle/working') / n).glob('*.npz'))) for n in MODELS}, 'file đã có')\n"
            "z = np.load(sorted((Path('/kaggle/working') / 'aiwp_graphcast').glob('*.npz'))[0])\n"
            "tp = z['member0'][:, CHANNELS.index('tp')]\n"
            "print('GraphCast tp (m/6h) trung bình theo hạn:', np.round(np.nanmean(tp, axis=(1, 2)) * 1000, 2), 'mm')",
        ],
    },
    "09_eval_aiwp": {
        "title": "09 · Chấm GraphCast, Pangu-Weather, FourCastNet, Aurora cùng GNN-L-Sat-R12 trên các lần khởi đầu chung",
        "intro": "**GPU T4 ×1, Internet: Off** được. Khoảng 1 giờ.\n"
                 "**Input cần gắn:** output `00a` (stats), `00c` (cache test + climatology), output notebook train có "
                 "`v3_star_r12/best.pt`, và output notebook `08_aiwp_download`.\n\n"
                 "Chấm theo cặp trên đúng các lần khởi đầu 00/12 UTC mà kho AIWP có, cùng ERA5 làm đáp án (lần khởi đầu thiếu được bỏ qua).\n\n"
                 "Kết quả: `/kaggle/working/v3_star_r12/eval_mask/` — tải cả thư mục về, đổi tên thành `eval_mask_aiwp`.",
        "cells": [
            "CKPT = 'v3_star_r12/best.pt'\n"
            "!wfsea evaluate --config configs/v2.yaml --ckpt {CKPT} eval.split=test eval.tb_policy=mask eval.n_starts=120 \\\n"
            "    \"eval.external=[aiwp_graphcast,aiwp_pangu,aiwp_fourcastnet,aiwp_aurora]\" paths.scratch=/kaggle/tmp/c",
            "import pandas as pd, json\n"
            "o = '/kaggle/working/v3_star_r12/eval_mask'\n"
            "d = pd.read_csv(f'{o}/metrics_raw.csv')\n"
            "x = d[(d.region == 'all') & d.channel.isin(['t2m', 'u10', 'v10', 'msl', 'z500']) & d.lead_h.isin([24, 72])]\n"
            "common = x[x.model == 'aiwp_graphcast'].start.unique()\n"
            "print(len(common), 'lần khởi đầu chung')\n"
            "display(x[x.start.isin(common)].groupby(['channel', 'lead_h', 'model']).rmse.mean().unstack().round(3))",
        ],
    },
}


def to_ipynb(nb: dict) -> dict:
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    cells = [md(f"# {nb['title']}\n\n{nb['intro']}"), code(BOOTSTRAP)] + [code(c) for c in nb["cells"]]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    out = HERE / "notebooks"
    out.mkdir(exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        (out / f"{name}.ipynb").write_text(json.dumps(to_ipynb(nb), indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", out / f"{name}.ipynb")


if __name__ == "__main__":
    main()
