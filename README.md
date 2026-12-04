# 全自動動物眼部分割與像素量測

本專案使用 COCO 圖片中的貓，將動物實例分割與眼部分割結果轉換成二維影像量測：每隻貓的左右眼中心距離，以及不同貓之間的右眼中心距離。正式推論只輸入圖片，由模型自動產生眼部提示與遮罩，不使用人工點選、驗證座標或圖片 ID 對照答案。

專案包含可執行程式、網頁操作介面、FastAPI、CLI、Docker 設定、模型下載與雜湊檢查、測試資料、實際結果及評估程式。[GitHub 儲存庫](https://github.com/hiFinn/Wiwynn_Q1) 為私人儲存庫，需取得存取授權。

**第二版正式 GPU、CPU 與 Linux CPU 容器推論已在兩張已知案例各取得 2 隻貓、4 個眼部遮罩及 3 項距離，程式測試、介面與交付檔案驗證完成，依原題兩圖示範及提交項目已具備交卷條件。** 新增五張固定 body 測試仍漏掉 11 隻貓中的 4 隻，與普通 Mask R-CNN v2 相同，沒有證明新圖片上的全面改善。兩張原始圖片均為第二版已知開發／回歸案例；333772 不再是未使用的測試圖，眼距亦尚無新盲測驗證。[本次 CI 紀錄](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47299502671)

## 第二版驗證狀態

| 驗證範圍 | 資料角色 | 第二版狀態 |
|---|---|---|
| COCO 555705、333772 | 已知開發／回歸；有動物與人工覆核眼部參考 | 正式 GPU 重跑均為 `complete`，各 2 隻／4 眼／3 距離 |
| 新增 10 張 COCO 圖片 | body 開發比較；只有官方動物輪廓參考 | 第二版 TP 19／FP 1／漏檢 1；precision／recall 均 0.95 |
| 另 5 張固定 COCO 圖片 | 凍結後 body 測試；沒有眼部參考 | TP 7／FP 0／漏檢 4；recall 7/11，只有 3/5 圖的全部 body 配對成功 |
| 本機 CPU | 正式模型推論 | 兩圖均為 `complete`；4 threads 下約 15.96／22.51 秒，不含初始化 |
| Docker／CI | 容器、API 與實際推論流程 | Linux CPU 映像建置、非 root 啟動及雙圖實際推論全部通過 |
| 本機 API／網頁與離線交付 | 實際操作與解壓後重評 | API 雙圖、網頁第二張完整操作及四條離線重評通過 |

| 第二版已知案例 | 全參考 body IoU | 全參考 eye IoU | 距離 coverage | 距離 MAE | 最大距離誤差 |
|---|---:|---:|---:|---:|---:|
| 555705 | 0.9188 | 0.7798 | 3/3 | 0.3185 px | 0.5784 px |
| 333772 | 0.7457 | 0.7329 | 3/3 | 0.7139 px | 1.0929 px |

數值來自正式 `AnalysisService` 的原圖推論與保存遮罩重評。逐隻輪廓、逐筆距離、與第一版比較及驗證紀錄見 [第二版成果報告](docs/v2_results.md)。新增 15 張只有動物輪廓標註，不能用來宣稱眼部分割或眼距的獨立泛化能力。

五張固定測試的全參考 body IoU 為 **0.535731**；375493 三隻貓全部漏檢，398810 漏一隻。[固定測試比較](results/v2/body_test/comparison.json) 的預先指定「不低於比較基準」關卡通過，是因兩方案指標完全相同，**不代表五張都成功，也不是第二版提升了這五張圖的表現**。

![第二版 COCO 333772 已知回歸圖的自動分割與量測](results/v2/known_cases/333772/overlay.png)

第一版漏檢、錯誤眼部遮罩、原始指標與疊圖完整保留於 [第一版歷史報告](docs/results.md) 及 `results/development/`、`results/held_out/`，不以新版成功值覆寫。兩版距離都定義為**原圖像素平面的眼部遮罩質心距離**，不是瞳孔距離、毫米或三維真實眼距。

## 模型與技術棧

| 階段 | 技術 | 用途與選擇原因 |
|---|---|---|
| 初始動物輪廓 | Mask R-CNN ResNet50-FPN v2，COCO 預訓練 | 產生貓實例框及像素遮罩；十張 body 開發圖的漏檢與多檢優於原版 |
| 頭部定位與關聯 | Grounding DINO Tiny，固定提示 `cat head.` | 從圖片辨識頭部，經通用篩選後與動物遮罩關聯，識別一個輪廓內可能有多隻貓的情況 |
| 重疊動物輪廓拆分 | SAM 2.1 Hiera Large，只在多頭群組需要時載入 | 以自己的頭部為正點、其他頭部為負點，自動拆分合併的實例；未能符合提示條件時保留失敗原因 |
| 眼部定位 | RTMPose-m / AP-10K，官方 ONNX | 優先在自動關聯的頭部框中定位解剖左右眼，避免姿態模型將兩隻貓混為一個目標 |
| 眼部分割 | SAM 2.1 Hiera Tiny | 由預測關鍵點自動產生局部點／框提示，再生成眼部遮罩 |
| 量測與評估 | NumPy、Pillow、OpenCV | 原圖座標還原、遮罩質心、歐氏距離、IoU／Dice／誤差與 coverage |
| 服務與介面 | FastAPI、Uvicorn、原生 HTML/CSS/JavaScript | 圖片上傳、Basic 登入、結果顯示與檔案下載 |
| 執行與驗證 | Python 3.12、PyTorch 2.6.0、Torchvision 0.21.0、ONNX Runtime、pytest、Ruff、Docker Compose | 本機 CPU／CUDA 推論、可重現測試及 CPU 容器設定 |

目前實作範圍固定為貓，沒有新增模型訓練或使用圖片 ID 決定推論答案。所有直接依賴版本列於 [requirements.txt](requirements.txt)，Grounding DINO 所需 Transformers／Hugging Face Hub／Tokenizers／Safetensors 四項固定版本已納入正式環境。官方權重來源、SHA256、Grounding DINO 固定 revision 與 SAM 2 原始碼 commit 列於 [configs/models.json](configs/models.json)。權重不放進 Git。

完整的模型理由、座標定義、評估公式、實體尺度條件與驗證流程見 [方法文件](docs/methodology.md)。

## 系統架構

![系統架構圖](docs/architecture.svg)

[Mermaid 原始檔](docs/architecture.mmd)。Browser 經 FastAPI 呼叫共用服務，CLI 直接呼叫同一服務。人工覆核參考標註只連到評估模組；模型推論僅接收圖片。

## 本地安裝

建議使用 **Python 3.12** 與 Git。已提供兩張眼距案例及新增 15 張 body 驗證圖片，不需下載完整 COCO。CPU 與 NVIDIA CUDA 均已完成兩張已知圖推論，執行條件與耗時見成果報告。以下指令皆在專案根目錄執行。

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

2026-12-04 已用此方式修復本機環境，避免依賴桌面程式會隨更新變動的內附 Python。`.python/`、`.venv/`、快取與帳密均不納入 Git。啟動指令可加 `-Port 8766` 更換埠號。升級第二版時需重新安裝 requirements 並執行模型下載步驟，不能只沿用第一版的三組權重。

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

### 模型下載與磁碟空間

`python scripts/download_models.py` 依 `configs/pipeline.json` 下載／驗證目前設定需要的權重；第二版完整流程需要 Mask R-CNN v2、RTMPose、SAM Tiny、Grounding DINO Tiny、SAM Large 五組。Grounding DINO 是八個檔案的模型資料夾，每個檔案均驗證 SHA256，使用固定 revision 的 safetensors。

```sh
python scripts/download_models.py
python scripts/download_models.py --all
```

第一行只處理正式設定需要的模型；第二行額外下載模型清單中的歷史比較權重，重跑原版 detector 比較時才需要。五組正式權重共 12 個必要檔案，已量得 **1,984,703,807 bytes，約 1.985 GB／1.848 GiB**；Python 套件、Docker 映像與下載快取另占空間。本機 CPU 4 threads 的兩圖推論約 15.96／22.51 秒，不含服務初始化，首次執行另需載入模型；這不是所有硬體的效能保證。[完整資源與時間定義](docs/v2_results.md)

## 操作介面、API 與測試帳號

啟動後開啟：

- [操作介面](http://127.0.0.1:8765/)：上傳圖片，或選擇 COCO 555705／333772「已知開發回歸圖」，檢視分割疊圖與距離表。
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

schema 1.1 只有偵測到至少兩隻動物、每隻雙眼距離有效、至少一組跨動物右眼距離有效，且沒有未解決的頭身關聯時才回傳 `status=complete`（量測項目齊全）。第二版新增可選的 `instance_guidance` 診斷；多頭輪廓無法拆分時停止該群組的眼部量測，未對應身體的頭部候選也會阻擋完成，即使另外兩隻動物已有三項距離。

其他狀態為 `insufficient_animals`、`partial`、`unmeasurable` 或 `no_supported_animals`；`completion` 與 `warnings` 說明缺漏。`bbox` 仍為動物身體框，`head_bbox`／`pose_bbox` 另行保存。這不代表模型一定正確，`accuracy_verified` 固定為 `false`；沒有新診斷欄位的舊結果仍可讀取。

服務內的 coverage 以**已偵測實例**為分母，無法自行證明沒有漏檢；評估報告另外使用**參考標註中的真實實例／眼睛／距離**為分母。原封存 schema 1.0 的 `status=ok` 沒有這個完整性判定，不應當作題目完成。

## CLI 推論與輸出

以下 `python` 代表虛擬環境 Python。Windows 未啟用虛擬環境時，將它替換成 `.\.venv\Scripts\python.exe`。

```sh
python -m animal_metrology.cli --image data/images/000000555705.jpg --output outputs/demo-run --device auto --config configs/pipeline.json
python -m animal_metrology.cli --image data/images/000000333772.jpg --output outputs/second-known-case --device auto --config configs/pipeline.json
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

重新評估第二版保存的兩張已知案例，不載入模型、不重新推論：

```sh
python scripts/evaluate_v2.py --output outputs/v2-recheck.json
```

輸出檔案必須不存在，避免覆寫既有報告。此命令讀取 [第二版保存結果](results/v2/known_cases/)。若要自行重新推論兩圖並另存結果：

```sh
python scripts/experiments/compare_known_cases.py --config configs/pipeline.json --output outputs/v2-known-rerun --device cuda
```

沒有 CUDA 時改用 `--device cpu`。輸出資料夾必須是新目錄。該腳本先完成圖片推論並存檔，再讀取參考標註評估；這仍是已知案例重跑。

重新評估第一版歷史開發結果：

```sh
python scripts/evaluate.py --prediction-dir results/development/555705 --image-id 555705 --output outputs/evaluation-development.json
```

重新評估已凍結版本的保留結果：

```sh
python scripts/evaluate.py --prediction-dir results/held_out/333772 --image-id 333772 --output outputs/evaluation-held-out.json --allow-heldout
```

兩條重評命令會自動使用 [原始程式快照](baselines/frozen_v1/README.md)，亦可明確指定 `--source-root baselines/frozen_v1`。快照保留原凍結來源及設定，評估另驗證原始預測、NPZ、資料 manifest 與標註雜湊；不需 Git 或網路，也不會因這次服務狀態修正而改寫歷史成績。

重新驗證第二版固定五張 body 測試的保存遮罩、逐圖指標、彙總與接受判定：

```sh
python scripts/experiments/evaluate_hybrid_body.py recheck --freeze results/v2/freeze/body_test.json --output results/v2/body_test
```

此處 `--output` 指向既存測試資料夾；`recheck` 只讀取及重算，不改檔案或重新推論。上述四類重評皆已在解壓後專案通過，不需 Git、模型權重、網路或 GPU，但需先安裝所需 Python 套件。

333772 僅在第一版原始實驗中具有保留測試角色；第二版已用它診斷及選擇方案，新輸出不能交給歷史重評流程冒充原凍結結果。CPU FP32 與 GPU BF16 等執行精度可能造成差異，不能要求每個浮點數完全一致。

新增資料的固定選取、10 張開發／5 張 body 測試分工、候選凍結及接受條件見 [第二版驗證規劃](docs/v2_protocol.md)。驗證新增圖片的檔案、尺寸與 SHA256：

```sh
python scripts/experiments/prepare_validation.py verify
```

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

第二版已在 GitHub Actions 完成 Linux CPU 映像建置、非 root 啟動及雙圖真實推論。555705 與 333772 各取得 2 隻貓、4 個眼部遮罩、3 項距離；登入、原圖 RGB 雜湊、JSON／CSV 一致性與 PNG 下載／尺寸檢查全部通過。[Docker 驗證紀錄](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47299502671/job/144927818014) 對應程式版本 [`fadad8b`](https://github.com/hiFinn/Wiwynn_Q1/commit/fadad8b4411b2d4648b5dd31304ef600102cd9b2)。此 Windows 開發機沒有 Docker；遠端以 `docker run` 啟動，Compose 使用方式另列於上方。

## 資料、CSV 與授權來源

- [測試資料 CSV 範例](data/test_cases.csv)：原始圖片 ID、第一版 split、路徑、預期動物／眼睛／距離數與參考標註；第二版兩張均為已知案例，沒有改寫歷史 split。
- [555705 第二版量測 CSV](results/v2/known_cases/555705/measurements.csv)／[333772 第二版量測 CSV](results/v2/known_cases/333772/measurements.csv)：每張三項自動量測；[第一版 CSV](results/development/555705/measurements.csv) 另保留作歷史對照。
- [資料清單](data/manifest.json)：原圖、尺寸、來源、授權、實例 ID、標註出處與 SHA256。
- [官方動物輪廓](data/annotations/coco_instances.json)、[555705 眼部標註](data/annotations/eyes_555705_reviewed.json)、[333772 眼部標註](data/annotations/eyes_333772_reviewed.json)。
- [新增 15 張 body 資料清單](data/validation_v2/manifest.json)／[固定選取規則](data/validation_v2/selection.json)：各圖來源、授權、尺寸、SHA256 與開發／測試角色。

兩張圖均來自 COCO val2017，圖片 555705 的原始授權為 Attribution-ShareAlike，333772 為 Attribution；各自的來源 URL 與授權連結保留於資料清單。八個眼部參考多邊形中，一個由使用者描畫、七個由 AI 協助草擬，全部經使用者覆核。這些是人工覆核的 AI 輔助參考標註，不能宣稱為獨立專家精密真值。

照片、疊圖、COCO 標註與模型的個別授權及來源見 [第三方授權聲明](THIRD_PARTY_NOTICES.md)。

## 測試與驗證狀態

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check src tests scripts
node --test tests/test_ui.cjs
```

第二版正式預設設定已啟用後，本機全套 **351 項 pytest 與 20 項子測試、9 項前端回歸通過**，Ruff 與依賴一致性檢查通過（61 個已安裝套件相容）。GPU／CPU 真實模型結果及固定 body 測試另列於 [第二版成果報告](docs/v2_results.md)；程式測試通過不等於新圖片沒有漏檢。前端測試需安裝 Node.js，Python 服務本身不依賴 Node.js。

[GitHub Actions](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47299502671) 的 CPU 測試與 Docker 工作均成功；[CPU 測試紀錄](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47299502671/job/144927210202) 確認同樣的 351 項 pytest、20 項子測試、9 項前端測試、Ruff 及依賴檢查通過。受測程式版本為 [`fadad8b4411b2d4648b5dd31304ef600102cd9b2`](https://github.com/hiFinn/Wiwynn_Q1/commit/fadad8b4411b2d4648b5dd31304ef600102cd9b2)，後續提交僅補充本次驗證文件。本機 API 雙圖推論及網頁第二張圖片的完整操作亦已實測通過。

受測版本的交付 ZIP 預檢包含 434 個檔案，逐檔內容雜湊皆符合 Git blob；不含真實 `.env`、權重、`.git`、虛擬環境或快取。解壓後完成第二版已知兩圖、固定 body 測試、第一版開發與第一版保留結果四條離線重評，保存數值完全重現。歷史環境修復紀錄仍保留於 [狀態修復摘要](results/status_fix/regression_summary.json) 與 [第一版成果報告](docs/results.md)。交付與測試完成不等於已證明所有 COCO 圖片上的分割與量測準確度。

## 專案目錄

```text
configs/                 模型清單、目前推論設定與歷史凍結紀錄
baselines/frozen_v1/      原始凍結程式快照與歷史結果身分雜湊
data/                    原始兩圖與覆核標註；新增15圖官方body參考、manifest與CSV
docs/                    API、方法、第二版規劃／成果、第一版歷史報告及架構圖
models/                  本機下載的權重，不納入 Git
results/v2/              第二版已知案例、body開發／固定測試、凍結與實驗摘要
results/development/     第一版原始開發結果，保留不改寫
results/held_out/        第一版原始保留結果，保留不改寫
scripts/                 模型下載、離線評估及有界研究腳本
src/animal_metrology/    推論、量測、評估、CLI、API 與網頁介面
tests/                   單元、資料完整性、API 與輸出驗證
```
