# 第二版改善與驗證規劃

本規劃於 2026-12-04 在新增 body 測試集推論前建立。目的是診斷及改善第一版已知漏檢與眼部分割錯誤，保留原始失敗紀錄，並限制第二版成績所能支持的結論。它是本專案的工程驗證規劃，不是獨立外部研究預註冊。

## 既有兩張圖片的角色

COCO 555705 與 333772 都已被檢視、推論和分析；第二版將兩者列為**已知開發／回歸案例**。333772 對第一版的原始保留測試角色、原結果與評估報告仍保存在原位，不回填新的成功值，也不再把第二版對此圖的改善稱為新的盲測。

原 `data/manifest.json`、兩份使用者覆核眼部標註、`configs/frozen_pipeline.json` 與 `results/development/`、`results/held_out/` 不因這份規劃而修改。

## 新增圖片的固定選取與隔離

資料來源為官方 COCO `instances_val2017.json`。快取內有完整 5,000 張圖片及 36,781 個實例標註；SHA256 為 `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`，CRC32 `2e9b8b45` 與原官方 ZIP member 相符。

選取規則是**所有含至少兩個非 crowd 貓實例的 val2017 圖片**。不按影像大小、貓的姿態、眼睛可見性、模型分數或結果好壞篩選。符合規則的全集只有 17 張；排除既有兩張，新增資料為 15 張。因此本階段採完整符合條件集合，不為了湊足 30 張而混入單貓、其他物種或 COCO train 圖片。

| 角色 | 固定 COCO image IDs | 用途 |
|---|---|---|
| 新增開發 body 比較，10 張 | 39769、49810、63552、77396、187236、402473、411665、413395、551815、570664 | 原標註準備階段已快取的候選，允許模型比較及通用參數選擇 |
| 固定 body 測試，5 張 | 117374、375493、398810、409867、478393 | 選取時尚無本機圖片快取；候選凍結後才執行模型，不按結果換圖 |
| 既有開發／回歸，2 張 | 333772、555705 | 已知眼部分割與量測問題的診斷及回歸 |

這是按既有資料接觸狀態劃分的固定集合，不是隨機抽樣；`random_seed` 因此為 `null`，列表依 ID 排序。五張 body 測試圖可預先下載並檢查檔案格式、尺寸及 SHA256；在候選凍結前不執行模型、不看模型結果，也不以圖片內容重選名單。已快取的開發圖可能在前期準備時被檢視。此劃分不代表已證明上游預訓練資料從未包含這些圖片。

固定規劃位於 [selection.json](../data/validation_v2/selection.json)，圖片、原始來源 URL、Flickr 來源、各圖授權、尺寸、實例 ID 及 SHA256 位於 [manifest.json](../data/validation_v2/manifest.json)。[官方 body subset](../data/validation_v2/coco_instances.json) 保存完整 17 張符合條件圖片的 35 個非 crowd 貓實例，沒有眼部標註。

## 可以評估與不可以推論的範圍

新增 15 張僅有 **COCO 官方動物實例輪廓**，眼睛尚未經人工標註及覆核。因此本階段新增資料可以比較動物偵測、分開重疊實例及身體輪廓品質；不能據此報告獨立眼部 IoU、解剖左右正確率、眼距誤差或完整任務泛化率。

眼睛模型可以自動輸出數值，但沒有新眼部參考時，數值可計算性不等於準確度。原兩圖的眼部指標屬第二版開發／回歸成績。若後續需要獨立眼距驗證，應在看新測試推論結果前另建立人工覆核眼部輪廓、可見性及左右標註；不能把模型自己的輸出當真值。

## 比較順序與測試關卡

1. 分離動物候選／篩選、眼部定位及眼部分割的錯誤。診斷若使用參考動物框或眼部位置，必須標為 oracle／使用參考標註的診斷，不計入全自動成績。
2. 在既有兩圖及新增 10 張開發圖比較現有模型與有限候選。選擇依據應同時考慮漏檢、重複／錯誤實例、身體遮罩及眼部回歸，不只看動物總數。
3. 正式對 5 張 body 測試圖推論前，另保存候選程式、模型權重雜湊、設定、實例配對規則及接受條件。這份資料選取規劃不是程式凍結檔，不能代替此步。
4. 固定測試集一次比較並全部報告，包括失敗案例。若看過測試後再修改模型或參數，必須把該次結果標為開發後驗分析，不能重複宣稱同一測試集仍未使用。

body 指標沿用既有原圖像素遮罩及一對一最大總 IoU 配對。主要配對門檻為 IoU ≥ 0.5，同時提供與第一版 IoU ≥ 0.1 規則的補充結果；兩者分開標示。至少報告實例 micro precision／recall、漏檢／多檢數、全參考平均 body IoU 與 Dice，並提供逐圖結果。這些個案指標不是完整 COCO AP；看測試結果後不得更改門檻提高成績。

眼部開發／回歸同時檢查遮罩 IoU、中心誤差、距離 MAE／最大誤差及參考分母的量測覆蓋率；單純拒絕更多困難案例、只剩較容易樣本，不算已修復完整量測任務。正式模型推論只讀圖片，不得讀驗證標註或圖片 ID 對應答案。

## 正式 hybrid 的接受條件與一次測試

選定流程使用 Mask R-CNN v2 偵測 body，Grounding DINO 找出貓頭，僅在同一 body 對應多個有效頭部時，使用 SAM 2.1 Large 嘗試拆分；其餘 body 保留 v2 結果。姿態定位與眼部分割的準確性仍另以既有兩張覆核圖檢查。完整演算法及限制見 [方法說明](methodology.md)。這裡的 body runner 呼叫正式 `AutomaticPipeline.detect`，不給模型 COCO body 框或眼部真值。

五張測試推論前，固定以下接受條件：

- 既有兩張案例均須完整產生 2 隻貓、4 眼、3 筆所需距離，參考分母量測覆蓋率為 1；全參考平均 body IoU ≥ 0.7、全參考眼部平均 IoU ≥ 0.5、全部三筆距離 MAE ≤ 2 px。這兩張沿用原 IoU ≥ 0.1 配對規則。
- 五張新 body 測試必須同時執行普通 v2 baseline 與選定 hybrid。主要 IoU ≥ 0.5 下，hybrid 的 micro precision、micro recall、全參考平均 body IoU **三者均不得低於 baseline**，純浮點比較容忍值為 `1e-9`；任一指標未定義也不通過。IoU ≥ 0.1 僅為補充，不替代主要門檻。
- 不因測試結果改圖、改門檻或重選候選；若未通過，保留全部成績並如實報告，不能再調參後稱同一集合是新的保留測試。body 通過也不能推論新的眼距泛化已被驗證。

正式 runner 為 `scripts/experiments/evaluate_hybrid_body.py`，具備四個明確入口：

```sh
# 開發：只執行固定十張，必須使用尚不存在的 output 目錄。
python scripts/experiments/evaluate_hybrid_body.py development --config configs/experiments/v2_hybrid.json --output outputs/v2_body_development/new_run --device cuda --threads 4

# 凍結：不推論五張測試圖；重評已保存的 known cases 並驗證其產生時來源。
python scripts/experiments/evaluate_hybrid_body.py freeze --baseline-config configs/experiments/v2_body.json --selected-config configs/experiments/v2_hybrid.json --known-cases-dir results/v2/known_cases --freeze results/v2/freeze/body_test.json --device cuda --threads 4

# 正式測試：一次執行兩候選、全部五圖，不覆寫已存在的紀錄。
python scripts/experiments/evaluate_hybrid_body.py test --freeze results/v2/freeze/body_test.json --output results/v2/body_test --acknowledge-fixed-test

# 交卷後重現：只從保存遮罩重算，不讀模型權重、不推論、不改檔案。
python scripts/experiments/evaluate_hybrid_body.py recheck --freeze results/v2/freeze/body_test.json --output results/v2/body_test
```

freeze 保存兩候選設定、必要推論及評估來源、模型 manifest 與實際需要的權重 SHA256、固定資料及圖片 SHA256、執行環境與已知案例證據，另保存來源與設定快照。必要來源由本機 import 關係展開，含 pipeline、pose、head guidance、grounding、pose isolation、geometry、evaluation、reference 及 runner／模型選取 helper；不因無關 API、UI 或 README 變動阻斷已凍結比較。已知案例須具備真正產生當時的來源、權重、runtime 紀錄，且當前必要來源相同；不能事後補一份現況 hash 為舊推論背書。

test 在載入任何模型前檢查所有必要資料及權重確實列入凍結，拒絕更改 data/model 位置、設定或來源；每個候選前後也核對凍結檔原始 SHA256。一次執行紀錄固定在 `data/validation_v2/body_test_execution.json`，不隨 freeze 檔名改變；任何 `running`、`failed` 或 `completed` 紀錄都阻止再宣稱首次測試。這些是避免工程誤用的檢查，不是防止有人任意改寫程式或刪除紀錄的安全機制。若執行中斷，保留失敗紀錄，不默默重跑。

交付後使用 `recheck`，不重新消耗此測試集：它驗證 completed receipt → comparison → candidate summary → 各圖 JSON／NPZ 的 SHA256 串接，核對固定參考及評估程式，再從所有遮罩重新計算兩個門檻的逐圖與彙總成績及接受判定。此入口不要求原 GPU 或模型權重，只需專案的 Python 評估依賴；已有執行紀錄的 clone 仍可重現所報告的數學評估。它證明保存證據可重算，並不等於在新硬體重新完成推論。

## 十張開發圖的 body 比較結果

2026-12-04 以修復後環境的 CPU FP32、4 threads，使用相同 score=0.65、mask=0.5 條件完成兩模型比較。這十張共 20 個參考貓實例。主要 IoU ≥0.5 配對結果如下：

| 指標 | 原版 Mask R-CNN | Mask R-CNN v2 |
|---|---:|---:|
| 輸出實例數 | 24 | 20 |
| 正確配對實例 | 18 | 19 |
| 額外／錯誤實例 FP | 6 | 1 |
| 漏檢實例 | 2 | 1 |
| Micro precision | 0.7500 | 0.9500 |
| Micro recall | 0.9000 | 0.9500 |
| 全參考平均 body IoU | 0.7177 | 0.7938 |
| 全參考平均 body Dice | 0.7924 | 0.8616 |
| 所有參考動物都成功配對的圖片 | 8/10 | 9/10 |

v2 在這個開發集合減少多檢並改善平均輪廓重疊，仍漏掉 63552 的一隻貓，且 411665 多輸出一個實例。總預測數剛好等於 20，不代表每個實例都正確。此結果只供模型選擇，不代表獨立測試或眼距泛化成績。

兩模型的逐圖遮罩、框、分數、評估、實際設定及來源快照已保存在本機 `outputs/v2_body_development/`；全部 20 個 case 已從保存的 NPZ 重新計算，與 JSON 指標及兩個彙總逐項相同。另檢查多個預測重複命中同一動物、沒有任何預測的情況，以確保 FP、漏檢及全參考平均值的分母正確。5 張固定測試圖沒有參與本次比較。

正式 production hybrid 的十張開發結果另保存在 [results/v2/body_development](../results/v2/body_development/summary.json)。經過開發期頭部與 body 配對規則修正後，CUDA、4 threads 結果為 19 TP、1 FP、1 miss，micro precision／recall 均為 0.95，全參考平均 body IoU 為 0.7938867332。這與普通 v2 的 0.7938444233 幾乎相同，不能把極小差異解讀為廣泛改善。曾出現的 551815 重複實例在開發期修正；修正後才凍結，沒有以五張測試結果調整規則。

## 固定五張 body 測試的實際結果

2026-12-04 完成一次正式 paired test。凍結檔 [results/v2/freeze/body_test.json](../results/v2/freeze/body_test.json) SHA256 為 `409091b22de85e56050a76f1dd2d3b974d3e207cb581bc6e1e5482ae61ef8670`，紀錄 71 個必要輸入檔案的雜湊。測試開始前產生固定 cohort 的一次執行紀錄，完成後保持 `completed`；沒有重跑或更換測試圖片。

| 主要 IoU ≥ 0.5 指標 | 普通 v2 baseline | 選定 production hybrid |
|---|---:|---:|
| 官方參考貓實例 | 11 | 11 |
| 正確配對 TP | 7 | 7 |
| 額外／錯誤實例 FP | 0 | 0 |
| 漏檢 | 4 | 4 |
| Micro precision | 1.0000 | 1.0000 |
| Micro recall | 0.6364 | 0.6364 |
| 全參考平均 body IoU | 0.5357 | 0.5357 |
| 全參考平均 body Dice | 0.5800 | 0.5800 |
| 全部參考動物配對成功的圖片 | 3/5 | 3/5 |

兩候選在此五圖的成績相同，IoU ≥ 0.1 補充指標也相同。375493 漏檢 3 隻、398810 漏檢 1 隻；不能因為 precision 為 1 就說全數成功。預先宣告的三項**無退步**條件通過，但沒有顯示新圖 body 表現優於普通 v2，且測試仍有明顯漏檢。完整結果及逐圖遮罩位於 [comparison.json](../results/v2/body_test/comparison.json) 與各候選子目錄。

正式結果已使用前述 `recheck` 命令從保存遮罩離線重算，兩候選、全部五圖、兩個門檻、接受判定及雜湊鏈皆一致，過程沒有再次推論。上方 `freeze`／`test` 指令記錄當時操作；目前交付已有一次執行紀錄，審閱者應直接使用 `recheck`，不刪除 marker 重新聲稱首次測試。此結果與已知兩圖的完整量測修復共同支持工程改善，仍不足以宣稱任意多貓照片可完整量測或新的眼距泛化已獲驗證。

## 重現與資料授權

在已下載原版及 v2 官方 Mask R-CNN 權重的環境，執行固定十張開發圖的 CPU body 比較：

```sh
python scripts/experiments/evaluate_body_candidates.py --threads 4
```

此入口只接受登記的十張開發圖，沒有測試 split 選項。它直接重用正式 detector 的模型 registry 及 `detect` 邏輯，兩模型使用相同 score=0.65、mask=0.5 門檻；不載入 SAM 或姿態模型。每個模型輸出於 `outputs/v2_body_development/{v1,v2}/`，包含完整推論遮罩 NPZ、框與分數 JSON、逐圖評估、總表、實際設定及來源程式快照／雜湊。重跑須以 `--output outputs/另一個新目錄` 避免覆寫原紀錄。五張測試的正式推論必須另外通過前述凍結關卡，不能更改此腳本的 IDs 直接冒充未使用測試。

完整專案已提供這 15 張圖片和來源紀錄。驗證資料完整性，不需模型或網路：

```sh
python scripts/experiments/prepare_validation.py verify
```

若圖片檔案缺失，可從官方來源重新下載，並比對已記錄 SHA256：

```sh
python scripts/experiments/prepare_validation.py prepare
```

如持有完整官方 `instances_val2017.json`，可在另一個新資料夾重新產生選取規劃及 subset；原資料夾不可覆寫：

```sh
python scripts/experiments/prepare_validation.py init --source-annotations path/to/instances_val2017.json --directory outputs/rebuilt-validation-v2
python scripts/experiments/prepare_validation.py prepare --directory outputs/rebuilt-validation-v2
```

`init` 先驗證官方完整來源 SHA256，再重新計算所有符合條件的 ID；`prepare` 不會載入模型或建立眼部標註。完整官方 annotations ZIP 位址保存在 selection 的 source 欄位。Windows 未啟用虛擬環境時，以 `.\.venv\Scripts\python.exe` 取代上述 `python`。

各照片沿用原創作者授權，沒有改成程式碼授權；來源及授權連結逐圖保留於 manifest。此集合包含 Attribution-ShareAlike、Attribution-NonCommercial-NoDerivs 與 Attribution-NonCommercial-ShareAlike 2.0 授權，使用及再散布時須遵循各自條件。照片檔案保持原下載位元組，不在此準備流程產生裁切或改圖。COCO body 標註之授權另沿用專案 [第三方授權聲明](../THIRD_PARTY_NOTICES.md)。
