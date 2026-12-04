# 全自動動物眼部分割與像素量測

本專案使用 COCO 圖片中的貓，將動物實例分割與眼部分割結果轉換成二維影像量測：每隻貓的左右眼中心距離，以及不同貓之間的右眼中心距離。正式推論只輸入圖片，由模型自動產生眼部提示與遮罩，不使用人工點選、驗證座標或圖片 ID 對照答案。

專案包含可執行程式、網頁操作介面、FastAPI、CLI、Docker 設定、模型下載與雜湊檢查、測試資料、實際結果及評估程式。[GitHub 儲存庫](https://github.com/hiFinn/Wiwynn_Q1) 為私人儲存庫，需取得存取授權。

**目前結果：開發圖已自動完成兩隻貓、四眼與三項距離；保留測試圖有漏檢與右眼分割錯誤，未達同等效果。** 這是兩張圖片的可重現工程示範，不是已證明泛化能力的量測產品。

## 實際結果

| 圖片 | 配對動物／參考動物 | 可用眼部預測／參考眼睛 | 可用距離／預期距離 | 全參考眼部平均 IoU | 可用距離 MAE |
|---|---:|---:|---:|---:|---:|
| 555705，開發／展示 | 2/2 | 4/4 | 3/3 | 0.7799 | 0.2626 px |
| 333772，保留測試 | 1/2 | 2/4 | 1/3 | 0.1967 | 5.4808 px |

眼部「可用」代表有輸出遮罩，不代表遮罩正確。保留圖的一個右眼 IoU 為 0，跨動物右眼距離無法取得；其單一可計算距離的相對誤差為 20.26%。誤差必須與 coverage 同時閱讀，不能只呈現開發圖的低誤差。[完整實測與失敗分析](docs/results.md)

![開發圖自動分割與量測結果](results/development/555705/overlay.png)

開發圖的自動量測值：橘貓雙眼 **45.1474 px**、虎斑貓雙眼 **50.7830 px**、兩隻貓右眼間 **111.9680 px**。這些是眼部遮罩質心距離，不是瞳孔距離，也不是毫米或三維真實距離。

## 模型與技術棧

| 階段 | 技術 | 用途與選擇原因 |
|---|---|---|
| 動物輪廓 | Mask R-CNN ResNet50-FPN，COCO 預訓練 | 同時取得各貓實例的框、類別與像素遮罩 |
| 眼部定位 | RTMPose-m / AP-10K，官方 ONNX | 自動取得具解剖左右語意的眼部關鍵點 |
| 眼部分割 | SAM 2.1 Hiera Tiny | 由預測關鍵點自動產生局部點／框提示，再生成眼部遮罩 |
| 量測與評估 | NumPy、Pillow、OpenCV | 原圖座標還原、遮罩質心、歐氏距離、IoU／Dice／誤差與 coverage |
| 服務與介面 | FastAPI、Uvicorn、原生 HTML/CSS/JavaScript | 圖片上傳、Basic 登入、結果顯示與檔案下載 |
| 執行與驗證 | Python 3.12、PyTorch 2.6.0、Torchvision 0.21.0、ONNX Runtime、pytest、Ruff、Docker Compose | 本機 CPU／CUDA 推論、可重現測試及 CPU 容器設定 |

目前實作範圍固定為貓。所有直接依賴版本列於 [requirements.txt](requirements.txt)；官方權重來源、SHA256 與 SAM 2 原始碼 commit 列於 [configs/models.json](configs/models.json)。模型權重不放進 Git，透過下載腳本取得。

完整的模型理由、座標定義、評估公式、實體尺度條件與驗證流程見 [方法文件](docs/methodology.md)。

## 系統架構

![系統架構圖](docs/architecture.svg)

[Mermaid 原始檔](docs/architecture.mmd)。Browser 經 FastAPI 呼叫共用服務，CLI 直接呼叫同一服務。人工覆核參考標註只連到評估模組；模型推論僅接收圖片。

## 本地安裝

建議使用 **Python 3.12** 與 Git。已提供兩張原始圖片及標註，不需下載完整 COCO。CPU 可以執行；有相容 NVIDIA GPU 時可改用 CUDA。以下指令皆在專案根目錄執行。

```sh
git clone https://github.com/hiFinn/Wiwynn_Q1.git
cd Wiwynn_Q1
```

### Windows PowerShell：專案專用 Python（建議）

先安裝 [uv](https://docs.astral.sh/uv/getting-started/installation/) 與 Git，再執行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Device cpu
powershell -ExecutionPolicy Bypass -File scripts/start.ps1
```

有相容 NVIDIA 驅動時，把 `-Device cpu` 改成 `-Device cuda124`。腳本將固定的 Python 3.12.13 安裝到專案 `.python/`，建立 `.venv/`、安裝套件與測試工具、驗證模型雜湊，並在缺少 `.env` 時從範本建立。它不修改系統 Python、登錄檔或既有 `.env`；若原虛擬環境依賴已消失的 Python，會先移至 `.cache/venv-backup-*` 再重建。上述執行原則只作用於當次 PowerShell 程序。

2026-12-04 已用此方式修復本機環境，避免依賴桌面程式會隨更新變動的內附 Python。`.python/`、`.venv/`、快取與帳密均不納入 Git。啟動指令可加 `-Port 8766` 更換埠號。

### Windows PowerShell：手動安裝 CPU

若已取得專案資料夾，可直接從建立虛擬環境開始。指令使用完整的虛擬環境 Python 路徑，不需變更 PowerShell 執行原則。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=75" wheel
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
$env:SAM2_BUILD_CUDA = "0"
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe scripts/download_models.py
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m uvicorn animal_metrology.api:app --env-file .env --host 127.0.0.1 --port 8765 --workers 1
```

若沒有 `py` launcher，請以已安裝的 Python 3.12 執行檔取代第一行的 `py -3.12`。

### Linux：CPU

系統需具備 `python3.12`、其 venv 支援與 Git。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=75' wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-deps -e .
python scripts/download_models.py
test -f .env || cp .env.example .env
python -m uvicorn animal_metrology.api:app --env-file .env --host 127.0.0.1 --port 8765 --workers 1
```

安裝順序很重要：先安裝 PyTorch 與 build dependencies，再以 `--no-build-isolation` 安裝 SAM 2 所在的 requirements。`SAM2_BUILD_CUDA=0` 關閉 SAM 2 額外 CUDA extension 的編譯，不會禁止 PyTorch 模型使用 GPU。

### 選用 NVIDIA CUDA

本次 GPU 實測使用 PyTorch 2.6.0 / Torchvision 0.21.0 的 CUDA 12.4 wheels。若使用相容的 NVIDIA 驅動，將上述 **CPU PyTorch 安裝那一步**替換為以下指令，再繼續安裝其餘 requirements：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

Linux 已啟用虛擬環境時：

```sh
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

保留 `SAM2_BUILD_CUDA=0` 與後續的 `--no-build-isolation`。`.env` 的 `DEVICE=auto` 會使用可用裝置，也可設定 `cpu` 或 `cuda`；CLI 有相同的 `--device` 選項。[PyTorch 官方歷史版本安裝指令](https://pytorch.org/get-started/previous-versions/#v260)

## 操作介面、API 與測試帳號

啟動後開啟：

- [操作介面](http://127.0.0.1:8765/)：上傳圖片或選擇 COCO 555705，檢視分割疊圖與距離表。
- [API 互動文件](http://127.0.0.1:8765/docs)／[OpenAPI JSON](http://127.0.0.1:8765/openapi.json)。
- [API 使用文件](docs/api.md)：包含 PowerShell／POSIX curl、回應欄位、下載路由及錯誤碼。

| 本機測試帳號 | 值 |
|---|---|
| Username | `demo` |
| Password | `change-me-local` |

帳密由 `.env` 中的 `APP_USERNAME`、`APP_PASSWORD` 設定。除了 `/health`，介面、文件、上傳與結果下載均需要 HTTP Basic。服務一次只處理一張圖片，忙碌時回傳 `429`；缺少模型權重時回傳 `503`。第一次分析會載入模型。

Windows 上傳範例：

```powershell
curl.exe --user "demo:change-me-local" --form "file=@data/images/000000555705.jpg;type=image/jpeg" http://127.0.0.1:8765/api/analyze --output response.json
```

新版 schema 1.1 只有偵測到至少兩隻動物、每隻雙眼距離有效，且至少一組跨動物右眼距離有效時才回傳 `status=complete`（量測項目齊全）。其他狀態為 `insufficient_animals`、`partial`、`unmeasurable` 或 `no_supported_animals`；`completion` 與 `warnings` 說明缺漏。這不代表模型一定正確，`accuracy_verified` 固定為 `false`。

服務內的 coverage 以**已偵測實例**為分母，無法自行證明沒有漏檢；評估報告另外使用**參考標註中的真實實例／眼睛／距離**為分母。原封存 schema 1.0 的 `status=ok` 沒有這個完整性判定，不應當作題目完成。

## CLI 推論與輸出

以下 `python` 代表虛擬環境 Python。Windows 未啟用虛擬環境時，將它替換成 `.\.venv\Scripts\python.exe`。

```sh
python -m animal_metrology.cli --image data/images/000000555705.jpg --output outputs/demo-run --device auto --config configs/pipeline.json
```

也可使用安裝後的 `animal-metrology` 指令。每次執行會產生：

| 檔案 | 內容 |
|---|---|
| `overlay.png` | 原圖大小的動物輪廓、眼部遮罩、中心點與量測線 |
| `result.json` | 模型資訊、圖片身分雜湊、設定雜湊、實例、座標、距離與限制 |
| `measurements.csv` | 可供試算表讀取的逐筆距離，缺失值留空 |
| `masks.npz` | 原圖大小的動物與眼部二值遮罩，供離線評估 |
| `masks/*.png` | 各實例的獨立遮罩 |

左右眼是動物自身的左右；中心來自分割遮罩質心，不直接使用姿態模型提示點。缺少眼睛時中心／距離為 `null`，沒有實體校正時實體距離亦為 `null`。

## 評估與重現

評估程式只讀取已保存的預測與參考資料，不重新推論。先以動物遮罩 IoU 進行一對一配對，再按解剖左右比較眼睛。

重新評估隨專案提供的開發結果：

```sh
python scripts/evaluate.py --prediction-dir results/development/555705 --image-id 555705 --output outputs/evaluation-development.json
```

重新評估已凍結版本的保留結果：

```sh
python scripts/evaluate.py --prediction-dir results/held_out/333772 --image-id 333772 --output outputs/evaluation-held-out.json --allow-heldout
```

兩條重評命令會自動使用 [原始程式快照](baselines/frozen_v1/README.md)，亦可明確指定 `--source-root baselines/frozen_v1`。快照保留原凍結來源及設定，評估另驗證原始預測、NPZ、資料 manifest 與標註雜湊；不需 Git 或網路，也不會因這次服務狀態修正而改寫歷史成績。

若要檢查新版服務對保留圖的完成狀態，可執行：

```sh
python -m animal_metrology.cli --image data/images/000000333772.jpg --output outputs/known-failure-regression --device auto --config configs/pipeline.json
```

這是已知失敗回歸，不是新的盲測；新輸出不可交給歷史重評流程冒充原凍結結果。CPU FP32 與 GPU BF16 等執行精度可能造成細微差異，不能要求每個浮點數完全一致。保留圖表示本專案未用於調參，不保證上游預訓練模型從未看過該圖。任何後續模型改進需要新的開發資料與明確的測試規劃，不能根據這張保留圖反覆挑選設定，再把它當未使用的測試資料。

質心、歐氏距離、IoU、Dice、MAE、RMSE、相對誤差與 coverage 的公式及驗證細節見 [方法文件](docs/methodology.md)。本專案報告個案指標，沒有計算完整 COCO AP。

## Docker 部署

已提供 [Dockerfile](Dockerfile) 與 [compose.yaml](compose.yaml)。映像使用 Python 3.12 與 CPU PyTorch，單一 Uvicorn worker；本機模型資料夾以唯讀方式掛載，輸出保存於 named volume。主機端只發布 `127.0.0.1:8765`。

先下載模型並建立 `.env`，再啟動：

```sh
python scripts/download_models.py
test -f .env || cp .env.example .env
docker compose up --build -d
docker compose logs -f metrology
```

PowerShell 將建立 `.env` 那行改為 `if (-not (Test-Path .env)) { Copy-Item .env.example .env }`；若尚未啟用虛擬環境，下載腳本可使用 `.\.venv\Scripts\python.exe`。下載腳本只依賴 Python 標準函式庫，不必先載入模型。

```sh
docker compose down
```

`.env` 的 `PORT` 控制 Compose 的主機連接埠；本機 Uvicorn 則須同步調整 `--port`。容器內仍使用 8000。預設容器為 CPU 版，沒有宣稱 CUDA 容器支援已驗證。

**修復後 Docker 已在 GitHub Actions 的 Linux CPU 環境完成實際建置、非 root 啟動與端到端推論驗證。** 容器使用官方權重，對開發圖取得兩隻動物、四眼及三項距離，並通過新版 `complete` 與完整性欄位檢查；登入、JSON／CSV 一致性與疊圖尺寸亦通過。[本次 CI 驗證紀錄](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47288527080)。本機 Windows 沒有 Docker；遠端測試以 `docker run` 啟動，Compose 指令另外提供於上方。

## 資料、CSV 與授權來源

- [測試資料 CSV 範例](data/test_cases.csv)：圖片 ID、split、路徑、預期動物／眼睛／距離數與參考標註。
- [實際量測 CSV 範例](results/development/555705/measurements.csv)：開發圖的三項自動量測。
- [資料清單](data/manifest.json)：原圖、尺寸、來源、授權、實例 ID、標註出處與 SHA256。
- [官方動物輪廓](data/annotations/coco_instances.json)、[555705 眼部標註](data/annotations/eyes_555705_reviewed.json)、[333772 眼部標註](data/annotations/eyes_333772_reviewed.json)。

兩張圖均來自 COCO val2017，圖片 555705 的原始授權為 Attribution-ShareAlike，333772 為 Attribution；各自的來源 URL 與授權連結保留於資料清單。八個眼部參考多邊形中，一個由使用者描畫、七個由 AI 協助草擬，全部經使用者覆核。這些是人工覆核的 AI 輔助參考標註，不能宣稱為獨立專家精密真值。

照片、疊圖、COCO 標註與模型的個別授權及來源見 [第三方授權聲明](THIRD_PARTY_NOTICES.md)。

## 測試與驗證狀態

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check src tests scripts
node --test tests/test_ui.cjs
```

修復後本機驗證：**167 項 pytest 及 20 項子測試通過、7 項前端回歸通過**，Ruff 與依賴檢查通過。兩張圖片的 GPU 真實重跑分別回傳 `complete`、`insufficient_animals`；所有遮罩與原數值完全一致。[狀態修復回歸摘要](results/status_fix/regression_summary.json)。前端測試需安裝 Node.js；Python 服務本身不依賴 Node.js。

[GitHub Actions 設定](.github/workflows/ci.yml) 包含 CPU 測試、前端狀態回歸及 Docker 真實模型推論，使用開發圖 555705。[本次修復驗證紀錄](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47288527080) 的兩項工作均成功：167 項 Python 測試、20 項子測試、7 項前端回歸、Ruff、依賴檢查，以及 Docker 完整推論。驗證的程式版本為 [`f3122c7`](https://github.com/hiFinn/Wiwynn_Q1/commit/f3122c779bd156d4139c104d2ed1d7849c5fabbb)，後續提交只補充本段驗證文件。

已另從 Git 封裝並解壓完整專案 ZIP，確認包含 90 個提交檔案、不含虛擬環境／權重／真實 `.env`；解壓後不靠 Git 或網路即可重新評估兩張已保存結果，數值與原報告一致。詳細環境、數值與驗證界線見 [成果報告](docs/results.md)。

## 專案目錄

```text
configs/                 模型清單、推論設定與保留測試凍結紀錄
baselines/frozen_v1/      原始凍結程式快照與歷史結果身分雜湊
data/                    兩張 COCO 圖片、覆核標註、manifest 與 CSV
docs/                    API、方法、成果與架構圖
models/                  本機下載的權重，不納入 Git
results/                 已保存的開發與保留測試推論／評估結果
scripts/                 模型下載與離線評估
src/animal_metrology/    推論、量測、評估、CLI、API 與網頁介面
tests/                   單元、資料完整性、API 與輸出驗證
```
