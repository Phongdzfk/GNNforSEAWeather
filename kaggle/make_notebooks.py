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
    "08_weathernext_mini": {
        "title": "08 · WeatherNext 2 Mini (Google DeepMind) chạy từ ERA5 cho 120 lần khởi đầu năm test",
        "intro": "**Accelerator: GPU P100** (hoặc **TPU v5e-8** nếu có: nhanh hơn nhiều), **Internet: On** (bắt buộc).\n"
                 "Mô hình: checkpoint mở `WeatherNextCyclones_Mini_<2024` (1°, huấn luyện đến hết 2023 → năm 2026 hoàn toàn mới với nó). "
                 "Khởi tạo từ **ERA5** (kho ARCO-ERA5 công khai trên Google Cloud), giống v3*, nên phép so không bị lệch do trạng thái ban đầu.\n"
                 "**Input cần gắn:** không cần. Chạy lại được: lần khởi đầu nào đã có file thì bỏ qua — nếu phiên 12 giờ hết giữa chừng, "
                 "tạo version mới, gắn output của chính notebook này làm input và chạy tiếp (ô 2 tự chép file cũ sang).\n\n"
                 "Kết quả: `/kaggle/working/wn2_mini/<YYYYMMDDHH>.npz` (120 file, mỗi file khoảng 3–6 MB). "
                 "Không cần tải về: notebook 09 gắn output này để chấm điểm.",
        "cells": [
            "# 1) Cài WeatherNext (bản v0.3.0) và JAX cho đúng thiết bị. Chạy xong ô này thì KHÔNG cần restart.\n"
            "import subprocess, sys, shutil\n"
            "GPU = shutil.which('nvidia-smi') is not None\n"
            "pip = lambda *a: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *a], check=True)\n"
            "pip('--no-deps', 'git+https://github.com/google-deepmind/weathernext.git@v0.3.0')\n"
            "pip('chex', 'dm-haiku', 'dm-tree', 'fiddle', 'jraph', 'trimesh', 'rtree', 'pyproj', 'dinosaur-dycore',\n"
            "    'xarray_tensorstore', 'h5netcdf', 'gcsfs', 'google-cloud-storage', 'xarray<=2026.2.0',\n"
            "    'gdm-xarray-jax @ git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1')\n"
            "if GPU:\n"
            "    pip('-U', 'jax[cuda12]')\n"
            "else:\n"
            "    pip('-U', 'jax[tpu]', '-f', 'https://storage.googleapis.com/jax-releases/libtpu_releases.html')\n"
            "import jax; print('JAX', jax.__version__, '| backend:', jax.default_backend(), '| devices:', jax.local_devices())\n"
            "assert jax.default_backend() in ('gpu', 'tpu'), 'JAX không thấy GPU/TPU: kiểm tra Accelerator rồi chạy lại ô này'",
            "# 2) Tham số. N_MEMBERS phải chia hết cho số thiết bị (P100: 1, T4×2: 2, TPU v5e-8: 8).\n"
            "import json, os, glob, time, dataclasses\n"
            "from pathlib import Path\n"
            "import numpy as np, xarray as xr\n"
            "N_MEMBERS = 8 if jax.default_backend() == 'tpu' else 4\n"
            "N_STEPS   = 12                                   # 72 h\n"
            "BUDGET_H  = 11.0                                 # dừng an toàn trước giới hạn 12 giờ của Kaggle\n"
            "OUT = Path('/kaggle/working/wn2_mini'); OUT.mkdir(parents=True, exist_ok=True)\n"
            "for f in glob.glob('/kaggle/input/**/wn2_mini/*.npz', recursive=True):   # tiếp tục từ lần chạy trước\n"
            "    if not (OUT / Path(f).name).exists(): shutil.copy(f, OUT)\n"
            "STARTS = json.load(open(f'{DEST}/kaggle/data/test_starts_2026.json'))       # đúng 120 lần khởi đầu của v3*\n"
            "from wfsea.config import load_config\n"
            "from wfsea.constants import channel_name, make_channels\n"
            "d = load_config('configs/v2.yaml')['data']\n"
            "CHANNELS = [channel_name(v, l) for v, l in make_channels(d['surface_vars'], d['pressure_vars'], d['pressure_levels'])]\n"
            "print(len(STARTS), 'lần khởi đầu,', len(list(OUT.glob('*.npz'))), 'đã có |', len(CHANNELS), 'kênh')",
            "# 3) Tải cấu hình, trọng số và một file mẫu 1° (dùng làm khuôn dữ liệu) từ bucket công khai dm_graphcast\n"
            "from google.cloud import storage\n"
            "from weathernext.utils import checkpoint, data_utils, fiddle_config_io, rollout\n"
            "from weathernext.weathernext2 import fgn\n"
            "import haiku as hk, xarray_jax\n"
            "MODEL, SPLIT = 'WeatherNextCyclones_Mini', '2024'\n"
            "bucket = storage.Client.create_anonymous_client().get_bucket('dm_graphcast')\n"
            "config = fiddle_config_io.get_fiddle_config_by_name(f'weathernext2/configs/{MODEL}')\n"
            "with bucket.blob(f'weathernext2/params/{MODEL}_<{SPLIT}.npz').open('rb') as f:\n"
            "    ckpt = checkpoint.load(f, fgn.CheckPoint)\n"
            "tpl = 'weathernext2/dataset/source-hres_forecast_init-2024-10-07 00:00:00_res-1.0_levels-13_steps-12.nc'\n"
            "with bucket.blob(tpl).open('rb') as f:\n"
            "    template = xr.load_dataset(f).compute()\n"
            "task = config.task\n"
            "print(template.sizes, '\\ninputs:', task.input_variables)",
            "# 4) Hàm dự báo (theo notebook demo của DeepMind): GPU dùng attention 'triblockdiag', TPU chỉnh block size\n"
            "kw = config.predictor_kwargs['noisy_function_kwargs']['mesh_model_ctor'].keywords['transformer_kwargs']\n"
            "if jax.default_backend() == 'gpu':\n"
            "    kw['attention_type'] = 'triblockdiag_mha'\n"
            "else:\n"
            "    kw.update({k: 128 for k in ['block_q', 'block_kv', 'block_kv_compute', 'block_q_dkv', 'block_kv_dkv', 'block_kv_dkv_compute']})\n"
            "cfg_inf = fgn.PredictorConfig(task=config.task, predictor_constructor=config.predictor_constructor,\n"
            "                              predictor_kwargs=config.predictor_kwargs, predictor_wrappers=config.predictor_wrappers[:-1])\n"
            "@hk.transform\n"
            "def run_forward(inputs, targets_template, forcings):\n"
            "    return fgn.construct_predictor(cfg_inf)(inputs, targets_template=targets_template, forcings=forcings)\n"
            "run_jit = jax.jit(lambda rng, i, t, f: run_forward.apply(ckpt.params, rng, i, t, f))\n"
            "run_pmap = xarray_jax.pmap(run_jit, dim='sample')\n"
            "rngs = np.stack([jax.random.fold_in(jax.random.PRNGKey(0), i) for i in range(N_MEMBERS)], axis=0)",
            "# 5) ERA5 đầu vào từ ARCO-ERA5 (mở 1 lần; mỗi lần khởi đầu đọc 2 thời điểm t0−6h và t0, lấy điểm 1°)\n"
            "from wfsea.evaluation.weathernext import ARCO_URL, WeatherNextCached, arco_inputs_1deg, fill_template, pack_forecast\n"
            "arco = xr.open_zarr(ARCO_URL, chunks=None, storage_options=dict(token='anon'))\n"
            "print('ARCO-ERA5 đến:', arco.attrs.get('valid_time_stop_era5t') or arco.time.values[-1])\n"
            "def forecast(t0):\n"
            "    t0 = np.datetime64(t0, 'ns')\n"
            "    fields = arco_inputs_1deg(arco, [t0 - np.timedelta64(6, 'h'), t0])\n"
            "    batch = fill_template(template, fields, t0)\n"
            "    inp, tgt, frc = data_utils.extract_inputs_targets_forcings(\n"
            "        batch, target_lead_times=slice('6h', f'{N_STEPS * 6}h'), **dataclasses.asdict(task))\n"
            "    chunks = list(rollout.chunked_prediction_generator_multiple_runs(\n"
            "        predictor_fn=run_pmap, rngs=rngs, inputs=inp, targets_template=tgt * np.nan, forcings=frc,\n"
            "        num_steps_per_chunk=1, num_samples=N_MEMBERS, pmap_devices=jax.local_devices()))\n"
            "    return xr.combine_by_coords(chunks), fields",
            "# 6) Thử 1 lần khởi đầu: so +6 h với ERA5 tại thời điểm đó (t2m phải lệch cỡ 1 K, không phải hàng chục K)\n"
            "t0 = STARTS[60]\n"
            "tic = time.time(); pred, fields = forecast(t0); print(f'1 lần khởi đầu: {time.time() - tic:.0f} s (lần đầu gồm cả biên dịch JIT)')\n"
            "truth = arco_inputs_1deg(arco, [np.datetime64(t0, 'ns') + np.timedelta64(6, 'h')] * 2)\n"
            "p = pack_forecast(pred, CHANNELS, N_STEPS, box=(-90, 90, 0, 359))\n"
            "i = CHANNELS.index('t2m'); e = p['member0'][0, i] - truth['2m_temperature'][0]\n"
            "print('t2m +6h − ERA5 toàn cầu: RMSE =', float(np.sqrt(np.nanmean(e ** 2))), 'K')\n"
            "print('các kênh thiếu:', [c for c in CHANNELS if np.isnan(p['member0'][:, CHANNELS.index(c)]).all()])",
            "# 7) Chạy cả 120 lần khởi đầu (bỏ qua file đã có; dừng khi gần hết giờ)\n"
            "T0 = time.time(); done = 0\n"
            "for t0 in STARTS:\n"
            "    f = OUT / f'{WeatherNextCached.key(t0)}.npz'\n"
            "    if f.exists():\n"
            "        continue\n"
            "    if (time.time() - T0) / 3600 > BUDGET_H:\n"
            "        print('Hết thời gian: tạo version mới, gắn output này làm input và chạy tiếp.'); break\n"
            "    tic = time.time()\n"
            "    pred, _ = forecast(t0)\n"
            "    np.savez_compressed(f, init=np.str_(t0), **pack_forecast(pred, CHANNELS, N_STEPS))\n"
            "    done += 1\n"
            "    print(f'{t0}: {time.time() - tic:.0f} s  ({len(list(OUT.glob(\"*.npz\")))}/{len(STARTS)})', flush=True)\n"
            "print('xong', len(list(OUT.glob('*.npz'))), '/', len(STARTS))",
        ],
    },
    "09_eval_weathernext": {
        "title": "09 · Chấm WeatherNext Mini cùng v3* và AIFS trên đúng 120 lần khởi đầu",
        "intro": "**GPU T4 ×1, Internet: On** (để đọc AIFS từ dynamical.org), khoảng 1–2 giờ.\n"
                 "**Input cần gắn:** output `00a` (stats), `00c` (cache test + climatology), output notebook train có `v3_star_r12/best.pt`, "
                 "và output notebook `08` (thư mục `wn2_mini`).\n\n"
                 "Chấm theo cặp, cùng ERA5 làm đáp án. Vùng `grid1deg` = các điểm lưới đúng độ nguyên (lưới gốc 1° của WeatherNext Mini), "
                 "để so công bằng ở độ phân giải của nó. `wn2_mini` = 1 thành viên tổ hợp (giống dự báo tất định), "
                 "`wn2_mini_mean` = trung bình tổ hợp.\n\n"
                 "Kết quả: `/kaggle/working/v3_star_r12/eval_mask/` — tải cả thư mục về (đổi tên thành `eval_mask_wn` để khỏi lẫn).",
        "cells": [
            "!pip install -q 'dynamical-catalog>=0.8.0'\n"
            "CKPT = 'v3_star_r12/best.pt'\n"
            "!wfsea evaluate --config configs/v2.yaml --ckpt {CKPT} eval.split=test eval.tb_policy=mask eval.n_starts=120 \\\n"
            "    \"eval.external=[wn2_mini,wn2_mini_mean,aifs]\" \"eval.regions=[all,land,sea,mountain,plain,grid1deg]\" paths.scratch=/kaggle/tmp/c",
            "import pandas as pd, json\n"
            "o = '/kaggle/working/v3_star_r12/eval_mask'\n"
            "d = pd.read_csv(f'{o}/metrics_raw.csv')\n"
            "for reg in ['all', 'grid1deg']:\n"
            "    x = d[(d.region == reg) & d.channel.isin(['t2m', 'u10', 'v10', 'msl', 'z500']) & d.lead_h.isin([24, 72])]\n"
            "    print(reg); display(x.groupby(['channel', 'lead_h', 'model']).rmse.mean().unstack().round(3))\n"
            "print(json.load(open(f'{o}/eval_config.json')))",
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
