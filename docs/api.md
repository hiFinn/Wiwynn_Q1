# API 使用文件

本服務接收圖片，自動執行動物分割、眼部定位與分割，再輸出原圖像素座標中的距離。HTTP 請求不接受人工眼部提示、驗證標註路徑或任意伺服器檔案路徑。

- 操作介面：[http://127.0.0.1:8765/](http://127.0.0.1:8765/)
- Swagger UI：[http://127.0.0.1:8765/docs](http://127.0.0.1:8765/docs)
- OpenAPI JSON：[http://127.0.0.1:8765/openapi.json](http://127.0.0.1:8765/openapi.json)
- 健康檢查：[http://127.0.0.1:8765/health](http://127.0.0.1:8765/health)

## 啟動與登入

先依 [README](../README.md) 完成環境、模型與資料準備，將 `.env.example` 複製為 `.env`，在專案根目錄執行：

```sh
python -m uvicorn animal_metrology.api:app --env-file .env --host 127.0.0.1 --port 8765 --workers 1
```

Windows 可將 `python` 改為 `.\.venv\Scripts\python.exe`。服務使用一個 worker，讓同一份模型與推論鎖管理工作；不要以多個 worker 重複載入模型。

預設本機測試帳號為 `demo`，密碼為 `change-me-local`，透過 HTTP Basic 驗證。開啟操作介面或 `/docs` 時，瀏覽器會要求輸入帳密。可透過 `APP_USERNAME` 與 `APP_PASSWORD` 修改；這是可公開記載的本機示範帳號，不是任何外部服務憑證。

只有 `/health` 不需要登入。首頁、靜態介面、API 文件、上傳與結果下載都需要相同帳密。

路徑會依序使用 `PROJECT_ROOT`、包含 `configs/` 與 `data/` 的目前工作目錄、有效的原始碼 checkout；一般套件安裝而找不到 checkout 時使用目前工作目錄。`OUTPUT_DIR`、`SAMPLE_DIR` 的相對路徑以此專案根目錄解析。從其他目錄啟動時可明確設定 `PROJECT_ROOT`。Docker 固定使用 `/app`。

## 端點

| 方法與路徑 | 用途 | 成功回應 |
|---|---|---|
| `GET /health` | 檢查 HTTP 服務與推論忙碌狀態；不載入模型 | `200` JSON |
| `GET /api/samples` | 取得固定開發範例及上傳限制 | `200` JSON |
| `GET /api/samples/555705/image` | 取得開發範例原圖 | `200` JPEG |
| `POST /api/analyze` | 使用 multipart 欄位 `file` 上傳圖片並分析 | `200` 結果包絡 |
| `POST /api/analyze/sample/555705` | 分析固定開發範例，不需要 request body | `200` 結果包絡 |
| `GET /api/results/{job_id}` | 取得該次完整分析結果 | `200` JSON |
| `GET /api/results/{job_id}/result.json` | 下載完整結果檔 | `200` JSON 附件 |
| `GET /api/results/{job_id}/overlay.png` | 取得輪廓、眼部遮罩與量測線疊圖 | `200` PNG |
| `GET /api/results/{job_id}/measurements.csv` | 下載距離明細 | `200` CSV 附件 |

`job_id` 是伺服器產生的 UUID。結果儲存在 `OUTPUT_DIR/api_jobs/{job_id}/`，沒有接受使用者指定路徑的參數。持久化此輸出目錄後，重新啟動服務仍可用原本的 UUID 下載結果。預設 Compose 使用 named volume 保存輸出。

範例白名單只包含開發圖 `555705`。保留測試圖 `333772` 不提供為互動式調參範例。

## Windows PowerShell 範例

Windows 請使用 `curl.exe`，避免舊版 PowerShell 的 `curl` 別名產生不同參數行為。以下指令在專案根目錄執行。

健康檢查：

```powershell
curl.exe http://127.0.0.1:8765/health
```

上傳圖片，將 API 回應儲存為 `response.json`：

```powershell
curl.exe --user "demo:change-me-local" --form "file=@data/images/000000555705.jpg;type=image/jpeg" http://127.0.0.1:8765/api/analyze --output response.json
```

也可以使用固定開發範例：

```powershell
curl.exe --user "demo:change-me-local" --request POST http://127.0.0.1:8765/api/analyze/sample/555705 --output response.json
```

從成功回應取得下載網址：

```powershell
$response = Get-Content -LiteralPath response.json -Raw | ConvertFrom-Json
curl.exe --user "demo:change-me-local" ("http://127.0.0.1:8765" + $response.artifacts.overlay_url) --output overlay.png
curl.exe --user "demo:change-me-local" ("http://127.0.0.1:8765" + $response.artifacts.csv_url) --output measurements.csv
curl.exe --user "demo:change-me-local" ("http://127.0.0.1:8765" + $response.artifacts.result_url) --output result.json
```

## POSIX shell 範例

適用於 Linux、macOS 或 WSL：

```sh
curl --fail --user 'demo:change-me-local' \
  --form 'file=@data/images/000000555705.jpg;type=image/jpeg' \
  http://127.0.0.1:8765/api/analyze --output response.json
```

```sh
JOB_ID="$(python -c 'import json; print(json.load(open("response.json"))["job_id"])')"
curl --fail --user 'demo:change-me-local' \
  "http://127.0.0.1:8765/api/results/$JOB_ID/overlay.png" --output overlay.png
curl --fail --user 'demo:change-me-local' \
  "http://127.0.0.1:8765/api/results/$JOB_ID/measurements.csv" --output measurements.csv
curl --fail --user 'demo:change-me-local' \
  "http://127.0.0.1:8765/api/results/$JOB_ID/result.json" --output result.json
```

## 回應結構

`POST /api/analyze` 與開發範例端點回傳以下包絡。這是結構示意，不是某張圖片的推論結果：

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "result": {
    "image": {"width": 640, "height": 371},
    "model_info": {},
    "animals": [],
    "measurements": {
      "coordinate_space": "original_image_pixels",
      "calibration": null,
      "animals": [],
      "right_eye_pairs": [],
      "coverage": {}
    }
  },
  "artifacts": {
    "overlay_url": "/api/results/550e8400-e29b-41d4-a716-446655440000/overlay.png",
    "csv_url": "/api/results/550e8400-e29b-41d4-a716-446655440000/measurements.csv",
    "result_url": "/api/results/550e8400-e29b-41d4-a716-446655440000/result.json"
  }
}
```

主要欄位如下：

| 欄位 | 意義 |
|---|---|
| `result.image.width / height` | 解碼後原圖尺寸；API 不縮放或自動套用 EXIF 旋轉 |
| `result.model_info` | 模型、權重與推論設定等可追溯資訊 |
| `result.animals` | 每個辨識實例的 ID、類別、框、分數與左右眼資訊 |
| `result.measurements.coordinate_space` | `original_image_pixels`，座標為原圖 `(x, y)` |
| `result.measurements.calibration` | 本專案 COCO 範例為 `null`，不虛構實體比例尺 |
| `result.measurements.animals` | 各動物雙眼中心與雙眼距離 |
| `result.measurements.right_eye_pairs` | 不同動物之間的右眼距離，每個不重複配對一列 |
| `result.measurements.coverage` | 已偵測動物範圍內的可用量測數量／比例，不包含未偵測動物；以參考標註為分母的 coverage 見離線 `evaluation.json` |
| `artifacts` | 本次結果的 HTTP 下載網址；這些網址需要驗證 |

每個 `measurements.animals[]` 包含：

| 欄位 | 型別與說明 |
|---|---|
| `animal_id` | 字串或整數，對應該次推論的動物實例 |
| `left_eye_center`, `right_eye_center` | `[x, y]` 或 `null`；由眼部遮罩質心計算 |
| `inter_eye_distance_px` | 數值或 `null`，單位 px |
| `inter_eye_distance_physical`, `physical_unit` | COCO 未校正範例為 `null` |
| `status` | `ok` 或 `unavailable` |
| `reason` | 不可量測的原因，成功時為 `null` |

每個 `measurements.right_eye_pairs[]` 包含 `animal_a_id`、`animal_b_id`、`right_eye_distance_px`、`right_eye_distance_physical`、`physical_unit`、`status` 與 `reason`。

眼睛缺失或分割失敗時，距離使用 `null`，並回傳原因；不會使用 `0` 假裝成功。偵測不到可量測動物也可能是有效的 `200` 分析結果，需查看各量測的狀態與 coverage。真正的零距離仍是合法數值。

CSV 欄位為：

```text
measurement_type,animal_a_id,eye_a,animal_b_id,eye_b,x1_px,y1_px,x2_px,y2_px,distance_px,unit,status,reason
```

## 上傳與執行限制

- 預設檔案上限為 10 MB，可透過 `MAX_UPLOAD_MB` 設定。
- 預設解碼像素上限為 20,000,000，可透過 `MAX_IMAGE_PIXELS` 設定。
- 只接受可實際解碼的單張 JPEG、PNG、WebP；修改副檔名不能繞過格式檢查。
- HTTP multipart body 另有檔案上限加 64 KiB 的整體限制，包含未提供 Content-Length 的串流請求。
- 同時只執行一個推論工作。服務忙碌時立即回傳 `429`，不累積 GPU／模型工作佇列。
- 第一次推論才載入模型；`/health` 回應正常只代表 HTTP 服務存活，不代表模型權重已下載或量測準確度已驗證。
- 模型結果與人工作業標註分開；API 不會讀取驗證標註來產生答案。

## 錯誤回應

錯誤格式為 `{"detail": "原因"}`；FastAPI 的請求欄位驗證錯誤可能以陣列回傳 `detail`。

| HTTP 狀態 | 原因與處理 |
|---|---|
| `400` | 無效的 Content-Length 或 multipart 格式 |
| `401` | 缺少或錯誤帳密；回應包含 `WWW-Authenticate: Basic` |
| `404` | 未知範例、範例檔案未準備、結果不存在 |
| `413` | 檔案、HTTP body 或解碼像素超過限制 |
| `415` | 不支援的 MIME／圖片格式，或多影格圖片 |
| `422` | 缺少 `file` 欄位、圖片空白或損毀、UUID 格式錯誤 |
| `429` | 另一張圖片正在推論；回應包含 `Retry-After: 5`，待其完成後重試 |
| `503` | 模型權重或推論依賴未就緒；完成 README 的安裝／下載步驟後重試 |
| `500` | 推論或輸出建立失敗；查閱伺服器紀錄，HTTP 回應不提供內部路徑或堆疊 |

本機示範使用 HTTP Basic 與 loopback 位址；Compose 預設發布為 `127.0.0.1:8765`。
