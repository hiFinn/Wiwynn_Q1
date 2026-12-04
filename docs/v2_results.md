# 第二版成果與驗證紀錄

本報告區分正式服務推論、已知開發案例、額外 body 驗證及工程部署檢查。第二版已在原兩張圖片以 GPU、CPU 及 Linux CPU 容器取得完整自動量測，程式、介面、CI 與解壓後重評均已驗證。依原題兩圖示範及提交項目已具備交卷條件。五張固定 body 測試仍漏掉 11 隻貓中的 4 隻，與普通 Mask R-CNN v2 相同；**已知案例修復成立，新圖片的全面改善不成立，眼距亦尚無新盲測驗證。**

## 資料角色與結果來源

| 集合 | 數量 | 參考標註 | 第二版用途 |
|---|---:|---|---|
| 555705、333772 | 2 張／4 隻貓／8 眼 | COCO 動物輪廓與使用者覆核眼部多邊形 | 已知開發／回歸，驗證修正後的完整分割與量測 |
| 新增 body 開發集 | 10 張／20 隻貓 | COCO 官方動物實例輪廓 | 比較初始 detector 與完整頭部引導方案 |
| 固定 body 測試集 | 5 張／11 隻貓 | COCO 官方動物實例輪廓 | 候選凍結後比較，完整報告所有預定圖片 |

333772 在第一版有保留測試角色；其失敗被觀察後，第二版已使用它診斷及選擇方案，不能再次宣稱為未調參或新的盲測。原始 [第一版報告](results.md)、`results/development/`、`results/held_out/`、資料 manifest 與兩份覆核眼部標註保持不變。

新增 15 張沒有眼部參考，因此只能檢驗 body 偵測與輪廓品質，不能報告獨立眼距準確率。圖片按固定 COCO 規則及既有資料接觸狀態選取，並非隨機抽樣；上游預訓練模型是否曾接觸各圖亦不能由本專案保證。[完整選取與隔離規劃](v2_protocol.md)

## 正式第二版與第一版比較

以下第二版數字來自 `AnalysisService` 在 2026-12-04 的 GPU 真實推論。流程先將兩張圖片的推論結果全部存檔，再讀取參考標註評估；推論沒有使用驗證框、眼部座標或圖片 ID 查表。[保存結果](../results/v2/known_cases/) 每圖包含原尺寸遮罩、疊圖、JSON、CSV 與評估：[555705 評估](../results/v2/known_cases/555705/evaluation.json)、[333772 評估](../results/v2/known_cases/333772/evaluation.json)。

兩版均以原圖動物遮罩進行一對一最大總 IoU 配對，最低配對門檻 0.1。表中的 body／eye IoU 使用全部參考實例／眼睛為分母，未配對預測計零；距離誤差僅計算可用項目，因此必須與 coverage 一起閱讀。

| 圖片 | 版本 | 配對動物 | 可用眼睛 | 可用距離 | 全參考 body IoU | 全參考 eye IoU | 距離 MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| 555705 | 第一版歷史 | 2/2 | 4/4 | 3/3 | 0.880569 | 0.779908 | 0.262608 px |
| 555705 | 第二版正式 | 2/2 | 4/4 | 3/3 | 0.918759 | 0.779794 | 0.318516 px |
| 333772 | 第一版歷史 | 1/2 | 2/4 | 1/3 | 0.288739 | 0.196721 | 5.480791 px |
| 333772 | 第二版正式 | 2/2 | 4/4 | 3/3 | 0.745699 | 0.732856 | 0.713876 px |

555705 的第二版 body 輪廓較好，但眼距 MAE 從 0.262608 增至 0.318516 px；不是所有指標都提高。333772 恢復第二隻貓及跨動物右眼距離，四個眼部遮罩都有正的參考 IoU；原本一個右眼 IoU 為零的錯誤已不再出現。

333772 兩個 body 的個別 IoU 為 **0.643150、0.848248**。通過的工程門檻是「每圖全參考平均 body IoU ≥ 0.7」，並非每隻動物均達 0.7；上方貓的輪廓仍有不完整處。八個參考眼睛也只是使用者覆核的 AI 輔助標註，不能稱為獨立專家精密真值。

| 第二版已知圖 | 全參考 body Dice | 全參考 eye Dice | 最大眼部中心誤差 | 距離 RMSE | 最大距離誤差 |
|---|---:|---:|---:|---:|---:|
| 555705 | 0.957608 | 0.874921 | 1.347333 px | 0.388285 px | 0.578421 px |
| 333772 | 0.850360 | 0.843675 | 1.204617 px | 0.868781 px | 1.092930 px |

![555705 第二版自動輪廓、眼部遮罩與量測線](../results/v2/known_cases/555705/overlay.png)

![333772 第二版自動輪廓、眼部遮罩與量測線](../results/v2/known_cases/333772/overlay.png)

## 六項實際量測

`animal_1`／`animal_2` 是該次推論的實例 ID；跨版本應先按 body 配對，不能僅依編號當作同一隻動物。以下左右眼皆為動物自身的解剖左右。

| 圖片 | 量測項目 | 第二版預測 | 參考距離 | 絕對誤差 |
|---|---|---:|---:|---:|
| 555705 | animal_1 雙眼 | 45.236941 px | 45.272842 px | 0.035901 px |
| 555705 | animal_2 雙眼 | 50.896459 px | 50.555232 px | 0.341227 px |
| 555705 | 兩動物右眼 | 111.824164 px | 112.402584 px | 0.578421 px |
| 333772 | animal_1 雙眼 | 24.771175 px | 23.678244 px | 1.092930 px |
| 333772 | animal_2 雙眼 | 28.088334 px | 27.054103 px | 1.034231 px |
| 333772 | 兩動物右眼 | 136.234394 px | 136.248859 px | 0.014465 px |

距離從眼部二值遮罩質心計算，不直接用姿態提示點。COCO 圖片沒有相機校正、同平面尺度標記或深度資訊，故結果是二維像素距離；實體單位欄位維持 `null`。[量測公式與驗證方式](methodology.md)

## 為何更換這些步驟

僅調低原 detector 分數門檻會引入尾巴等誤檢，僅換成 Mask R-CNN v2 仍不能在第二張圖分出兩個實例。參考框／眼部位置的 oracle 診斷顯示定位與輪廓問題需要分開處理；這些人工參考介入的診斷不計為自動成果。

正式第二版先用 Mask R-CNN v2 保留一般動物輪廓，再以 Grounding DINO Tiny 的固定 `cat head.` 提示產生頭部候選。頭部候選經包含框抑制與 NMS，與身體遮罩關聯；單頭動物保留原 body，多頭群組才啟用 SAM 2.1 Large。自己的頭部中心是正點，其餘頭部中心是負點；外框若含多頭則不用作 box 提示。候選需包含正點、排除負點、面積大於 head box，再按模型分數選擇，不能按參考 IoU 挑遮罩。

RTMPose 使用關聯後的頭部框及原始 RGB 定位眼睛，眼部遮罩仍由 SAM 2.1 Tiny 產生。沒有採用依圖片顏色／ID 設計的文字提示、固定兩隻的數量規則、人工眼點或參考遮罩修補。此階段沒有微調或新增訓練。

研究中的 Tiny、BasePlus、Large、背景隔離、翻轉、logits 競爭、watershed 及幾何基準均保留摘要，未採用方案和失敗亦未刪除。[完整比較索引](../results/v2/experiments/README.md) 說明各次資料角色、研究環境及清理前原始來源快照；它們不是新測試集成績。

## 新增 body 開發比較

固定十張開發圖共 20 個參考貓實例。原版／v2 detector 比較使用 CPU FP32、4 threads；完整第二版使用 CUDA。三者均採分數門檻 0.65、遮罩門檻 0.5，主要配對門檻為 IoU ≥ 0.5。微小浮點差異不能歸因為方案提高準確度。

| 模型 | TP | FP | 漏檢 | Micro precision | Micro recall | 全參考 body IoU | 全參考 body Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 Mask R-CNN | 18 | 6 | 2 | 0.7500 | 0.9000 | 0.7177 | 0.7924 |
| Mask R-CNN v2 | 19 | 1 | 1 | 0.9500 | 0.9500 | 0.7938 | 0.8616 |
| 第二版完整頭部引導 | 19 | 1 | 1 | 0.9500 | 0.9500 | 0.793887 | 0.861672 |

完整選取說明見 [body 開發比較規劃](v2_protocol.md)；[原版 detector 摘要](../results/v2/body_baseline_development/v1/summary.json)、[v2 detector 摘要](../results/v2/body_baseline_development/v2/summary.json) 及 [完整第二版開發摘要](../results/v2/body_development/summary.json) 均隨專案提交，各自目錄保存十張的逐圖遮罩、評估與執行來源。第二版仍漏掉 63552 的一隻貓，411665 多檢一個實例。9/10 圖的全部參考 body 成功配對，但只有 8/10 圖輸出數恰與參考數相等；全參考配對不排除額外誤檢。

開發過程曾在 551815 發現頭身關聯造成重複拆分，於固定五張測試前修正通用排序，優先把位於 body 內的頭部關聯到較具體的小輪廓，再比較覆蓋率及分數。沒有使用圖片 ID 或參考遮罩作執行時判斷；修正前失敗摘要保留於 [實驗紀錄](../results/v2/experiments/)，目前表格僅使用正式修正後輸出。

## 固定五張 body 測試

測試 IDs 固定為 117374、375493、398810、409867、478393。候選程式、設定、模型與資料雜湊，以及接受條件在推論前凍結；比較普通 Mask R-CNN v2 與完整第二版，主要 IoU 配對門檻為 0.5，0.1 僅為補充結果。預先指定的 body 非退步關卡要求 precision、recall、全參考 body IoU 均不低於比較基準，浮點容差 1e-9。

2026-12-04 完成 [凍結](../results/v2/freeze/body_test.json) 後的固定配對測試。兩方案主要與補充門檻的指標完全相同：

| 指標，IoU ≥ 0.5 | 普通 Mask R-CNN v2 | 第二版完整頭部引導 |
|---|---:|---:|
| 圖片／參考貓 | 5／11 | 5／11 |
| 預測／正確配對 TP | 7／7 | 7／7 |
| 額外誤檢 FP／漏檢 | 0／4 | 0／4 |
| Micro precision | 1.000000 | 1.000000 |
| Micro recall | 0.636364 | 0.636364 |
| 全參考 body IoU | 0.535731 | 0.535731 |
| 全參考 body Dice | 0.579974 | 0.579974 |
| 所有參考 body 都配對的圖片 | 3/5 | 3/5 |

| 圖片 | 參考貓 | TP | FP | 漏檢 | 第二版全參考 body IoU |
|---|---:|---:|---:|---:|---:|
| 117374 | 2 | 2 | 0 | 0 | 0.824415 |
| 375493 | 3 | 0 | 0 | 3 | 0.000000 |
| 398810 | 2 | 1 | 0 | 1 | 0.446440 |
| 409867 | 2 | 2 | 0 | 0 | 0.752430 |
| 478393 | 2 | 2 | 0 | 0 | 0.923236 |

[配對比較 JSON](../results/v2/body_test/comparison.json)、[基準完整摘要](../results/v2/body_test/baseline_v2/summary.json)、[第二版完整摘要](../results/v2/body_test/selected_hybrid/summary.json) 與各圖的遮罩、框、分數及頭部診斷均保存。375493 的三隻貓全部漏檢，398810 漏一隻，沒有把這兩張從分母排除；IoU ≥ 0.1 的補充結果也沒有改善配對數。

預先指定的 `body_non_regression_passed=true` 只表示三個比較指標沒有下降。此處各項差值均為零，**不能解讀成新增方法提升這五張圖，或全部新圖均已成功**。Precision=1.0 是因七個輸出均正確配對，沒有消除四個漏檢。第二版主要拆分已有合併 body，並不保證恢復初始 detector 完全漏掉的動物。

五張沒有眼部標註，且此次只執行 body 評估，因此 3/5 是 body 完整配對比例，不是完整眼距任務成功率；獨立眼部分割與眼距泛化仍未驗證。測試結果未用來再調整本次候選。

## 執行環境與資源

已知案例正式 GPU 重跑使用專案專用 Python 3.12.13、PyTorch 2.6.0+cu124、Torchvision 0.21.0+cu124 與 NVIDIA GeForce RTX 4050 Laptop GPU（約 6 GB VRAM）。姿態 ONNX 在 CPU 執行；SAM 在支援的 CUDA 上使用 BF16 autocast。Grounding DINO 使用正式 requirements 的固定套件，沒有混用早期 `.cache/grounding_runtime`。

正式兩圖設定 SHA256：

```text
d4fee63ac8bff5601a3e18008acbb894f0e5697a7426690eef4e7ef93e44a56e
```

| 必要模型組 | 檔案數 | 實際 bytes |
|---|---:|---:|
| Mask R-CNN ResNet50-FPN v2 | 1 | 185,828,065 |
| RTMPose AP-10K ONNX | 1 | 54,478,120 |
| SAM 2.1 Hiera Tiny | 1 | 156,008,466 |
| Grounding DINO Tiny 與處理器／tokenizer | 8 | 690,305,545 |
| SAM 2.1 Hiera Large | 1 | 898,083,611 |
| 合計 | 12 | 1,984,703,807 |

必要權重約 1.985 GB／1.848 GiB；不含 Python 套件、Docker 映像、歷史模型、壓縮下載與快取。`download_models.py` 預設只處理目前設定需要的五組，`--all` 才額外取得清單中的歷史模型。實測檔案大小不等於記憶體或 GPU VRAM 需求。

最新保存的兩圖 GPU `inference_seconds` 分別為 1.6743、2.6106 秒，計時範圍是 `pipeline.predict`；不包含服務初始化、圖檔解碼或結果寫檔，多頭分割所需的延後載入若發生在此階段則包含在內。這是一輪已知案例記錄，不是多次平均效能基準。此輪在約 6 GB VRAM 的 RTX 4050 Laptop GPU 上完成，沒有發生記憶體不足；這不等於所有相同顯存容量的環境均已驗證。

正式 CPU 亦以相同模型與規則完成兩圖，4 threads 的記錄如下。[CPU 原始結果](../results/v2/cpu_known_cases/) 兩圖均為 `complete`、2 隻貓／4 眼／3 距離、參考距離 coverage 100%。CPU FP32 與 GPU 的數值略有差異，未為 CPU 另調參。

| 圖片 | CPU body IoU | CPU eye IoU | CPU 距離 MAE | CPU 推論秒數（不含初始化） |
|---|---:|---:|---:|---:|
| 555705 | 0.918821 | 0.777642 | 0.317906 px | 15.96 |
| 333772 | 0.744803 | 0.734905 | 0.705828 px | 22.51 |

第一次服務初始化及下載模型的等待時間未包含在表中；目前沒有宣稱冷啟動或不同硬體的端到端效能保證。

## 工程測試與提交狀態

第二版正式 GPU 已知案例兩張均回傳 `complete`，且離線參考評估均達 2/2 動物、4/4 眼睛、3/3 距離。服務額外保留頭部診斷：任何多頭群組拆分未解決或頭部未能關聯有效 body，都阻擋 `complete`；不能以另外兩隻成功動物掩蓋剩餘問題。`accuracy_verified` 固定為 `false`，準確度來自此處的離線比較。

| 檢查 | 目前證據 |
|---|---|
| 正式 GPU 兩圖 | 已完成，數值如上 |
| CPU 兩圖與推論耗時 | 已完成，兩圖 `complete`，4 threads 下 15.96／22.51 秒，不含初始化 |
| 最終全套 Python／UI／lint／依賴檢查 | 正式預設啟用後，351 項 pytest＋20 項子測試、9 項 UI 通過；Ruff 通過，61 個套件依賴相容 |
| 新版 Docker 與 GitHub Actions | Linux CPU 建置、非 root 啟動及雙圖推論通過；單元／API／UI／lint／依賴工作亦全部成功 |
| 本機 API／網頁 | API 兩圖及網頁第二張圖片的完整操作實測通過 |
| ZIP 與離線交付 | 434 個檔案逐檔符合 Git blob；解壓後四條離線重評通過，數值完全重現 |
| 額外 body 開發 | 已完成，19 TP／1 FP／1 漏檢，P/R=0.95 |
| 固定五張 body 測試 | 已完成，與基準相同：7 TP／0 FP／4 漏檢；不退步關卡通過但沒有改善 |

新版 smoke 預設逐張處理兩圖，檢查精確 2 cats／4 eye-mask artifacts／3 distances、原始 RGB 雜湊、量測距離重算、JSON／CSV 一致性、PNG 尺寸及下載認證。部署健康檢查或 API 200 本身不足以證明分割、量測或完整任務成功。

本次受測程式 commit 為 [`fadad8b4411b2d4648b5dd31304ef600102cd9b2`](https://github.com/hiFinn/Wiwynn_Q1/commit/fadad8b4411b2d4648b5dd31304ef600102cd9b2)，[GitHub Actions 執行紀錄](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47299502671) 的兩項工作均成功：

- [CPU 測試工作](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47299502671/job/144927210202)：351 項 pytest、20 項子測試、9 項 Node UI 測試、Ruff 與依賴檢查通過。
- [Docker 工作](https://github.com/hiFinn/Wiwynn_Q1/actions/runs/47299502671/job/144927818014)：Linux CPU 映像建置、非 root 啟動成功，日誌確認 555705、333772 各有 2 animals／4 eyes／3 measurements，並通過登入、原始 RGB hash、JSON／CSV／PNG 檢查。

後續提交僅記錄上述驗證文件，未改動受測程式。受測版本的 ZIP 預檢逐一比對 434 個檔案與 Git blob，全部相同；壓縮檔不含真實 `.env`、模型權重、`.git`、虛擬環境與快取。解壓後的四條重評在禁止 Git／模型檔讀取、網路連線及 GPU 的條件下完成，保存指標完全重現；執行前仍須安裝所需 Python 套件。

## 離線重評

在專案根目錄執行第二版已知案例重評：

```sh
python scripts/evaluate_v2.py --output outputs/v2-recheck.json
```

此命令不載入模型、不重新推論，只從 `results/v2/known_cases/` 的 JSON／NPZ 重建結果，與原始參考標註比較。輸出檔必須不存在。Windows 未啟用虛擬環境時，使用 `.\.venv\Scripts\python.exe` 替代 `python`。

固定 body 測試使用另一個只讀重評入口；`--output` 指向既存結果資料夾，不會寫入或重新推論：

```sh
python scripts/experiments/evaluate_hybrid_body.py recheck --freeze results/v2/freeze/body_test.json --output results/v2/body_test
```

解壓後亦已驗證兩條第一版歷史重評：

```sh
python scripts/evaluate.py --prediction-dir results/development/555705 --image-id 555705 --output outputs/evaluation-development.json
python scripts/evaluate.py --prediction-dir results/held_out/333772 --image-id 333772 --output outputs/evaluation-held-out.json --allow-heldout
```

第一版歷史結果仍使用 `scripts/evaluate.py` 及 `baselines/frozen_v1/` 的快照驗證；新結果不能冒用原始保留測試凍結身分。眼部只在兩張已知圖上完成回歸，後續若要宣稱新圖片的眼距能力，需要另建未參與選模的人工覆核眼部資料。
