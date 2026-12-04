# 全自動動物眼部分割與影像量測方法

本專案選擇 COCO 的貓作為題目允許的動物類別。正式推論只接收圖片，由模型產生動物輪廓、眼部位置、眼部遮罩與距離。人工覆核標註僅供評估使用；推論不讀取 COCO 實例框、VIA 眼睛座標、圖片 ID 對照答案或手動點選。

## 模型組成與選擇理由

| 階段 | 模型 | 輸入與輸出 | 選擇理由 |
|---|---|---|---|
| 動物實例分割 | Torchvision Mask R-CNN ResNet50-FPN，COCO 預訓練權重 | 圖片 → 貓的類別、信心分數、框與遮罩 | 可同時區分多個動物實例，且有可重現的官方模型與權重 |
| 動物眼部定位 | RTMPose-m，AP-10K，官方 ONNX 模型 | 模型偵測的動物框 → 動物關鍵點與響應分數 | 提供動物自身左右眼的語意，讓分割提示自動產生 |
| 眼部分割 | SAM 2.1 Hiera Tiny | 眼部裁切、由姿態模型產生的點／框 → 像素遮罩 | 支援局部提示式分割，Tiny 版本降低執行資源需求 |

Mask R-CNN 的官方輸出包含每個實例的框、分數與分割遮罩。[Torchvision 文件](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html)

AP-10K 的官方關鍵點定義為索引 0=`L_Eye`、索引 1=`R_Eye`；這是動物自身的左右，不能依畫面 x 座標重新命名。[AP-10K 關鍵點定義](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py)、[RTMPose 動物模型](https://github.com/open-mmlab/mmpose/blob/main/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose_ap10k.md)

SAM 的提示由前一階段自動生成，因此整體推論不需要人工點選。SAM 輸出的預測品質分數是模型自己的估計，並不等於本專案相對參考標註計算的 IoU。[SAM 2 官方專案與影像推論](https://github.com/facebookresearch/sam2)

模型路徑、官方下載來源及權重雜湊列於 `configs/models.json`。信心門檻、裁切比例與遮罩品質條件列於 `configs/pipeline.json`。模型沒有辨識能力的隱藏眼睛不應從幾何對稱性補出；低響應、無有效遮罩或雙眼遮罩過度重疊等情況須回報不可量測。

### 第二版的頭部引導

第二版保留上述眼部 Tiny SAM 與量測定義，將身體 detector 換成 Mask R-CNN ResNet50-FPN v2，並加入固定提示 `cat head.` 的 Grounding DINO Tiny。這項設計處理「一個身體框包含兩隻貓，使姿態模型反覆定位同一個頭」的已知失敗。

頭部候選先排除包含更小頭框的過大外框，再以固定 NMS 去重；每個頭只能歸屬一個預測身體，關聯依據是頭中心及頭框內的 body mask 覆蓋比例。沒有頭框的身體保留原姿態路徑；單頭身體保留 v2 輪廓，改以頭框定位眼睛。身體框與姿態輸入框分別保存，不能把頭框冒充動物全身框。

若同一身體含多個頭，使用獨立 SAM 2.1 Hiera Large 產生實例遮罩：自己的頭中心為正點、其他自動頭中心為負點，包含多個頭的模糊外框不作 box prompt。只接受包含自己的中心、排除其他中心、面積大於頭框面積的候選，再按 SAM 品質分數選擇。整組拆分成功才替換原輪廓；部分失敗會保留未解決紀錄、停止該組眼距量測。未關聯頭或未解決實例也會阻擋整體 `complete`。

這些提示全部來自圖片的模型預測，不讀取 COCO 框或驗證眼睛。正式方案沒有微調權重，也不需要人工點選。比較過的背景隔離、翻轉推論及較小身體 SAM 屬研究選項，未因個別數值較好而全部疊加啟用；完整選擇與資料界線見 [第二版驗證規劃](v2_protocol.md)。

## 座標、眼部範圍與距離

眼部參考區域定義為上下眼瞼內**實際可見的眼睛表面**，包含虹膜與瞳孔，排除眼皮、毛髮與淚痕。本專案量的是眼部遮罩中心距離，不能直接稱為瞳距。

所有遮罩均還原成原始圖片的 H×W 二值陣列。左上像素中心為 `(0,0)`，x 向右、y 向下；陣列存取為 `mask[y,x]`。姿態網路中的縮放／仿射座標先逆變換回原圖，眼部裁切中的遮罩再依裁切偏移放回原圖，才能計算跨動物距離。放大預覽不會增加原始影像資訊。

設二值眼部遮罩的前景集合為 M，像素數為 N，質心為：

$$
c_x=\frac{1}{N}\sum_{(x,y)\in M}x,\qquad
c_y=\frac{1}{N}\sum_{(x,y)\in M}y.
$$

N=0 或眼睛不可取得時，中心與距離輸出 `null`，不能輸出 0 冒充有效值。兩個有效中心重合時，數學上的零距離仍是有效結果，與缺失資料不同。

兩個中心 p、q 的影像平面距離為：

$$
d_{px}(p,q)=\sqrt{(p_x-q_x)^2+(p_y-q_y)^2}.
$$

此公式分別套用於每隻動物的左右眼，以及任意兩隻動物的右眼。系統輸出所有不重複的跨動物右眼配對；若有 k 隻動物，最多有 k(k−1)/2 組。

## 實體單位的適用範圍

一般 COCO 照片沒有本專案可用的尺度校正，因此預設只輸出像素距離。頭部轉動、透視與不同深度會改變影像投影距離，不能據此宣稱真實三維眼距。

若另有已知實體長度 L 對應 l 個像素，且量測兩點與參考物均位於適用的校正平面、可使用單一等向尺度，才可換算：

$$
d_{physical}=d_{px}\frac{L}{l}.
$$

校正字典須明確提供 `reference_length`、`reference_pixels`、`unit` 與 `same_plane=true`。此旗標是使用者對量測條件的聲明，不是軟體自動證明共平面；不同深度的動物不能直接共用比例尺。沒有校正時，實體距離為 `null`。

## 參考標註與光柵化

動物全身輪廓來自 COCO 官方實例多邊形。眼部共有八個已覆核多邊形，其中一個由使用者描畫、七個由 AI 協助草擬，再經使用者檢視原圖與疊圖確認。這些是**人工覆核的 AI 輔助參考標註**，不應宣稱為獨立專家精密真值，也不是由待評估的分割模型生成。

`reference.py` 對 COCO 與 VIA 多邊形使用相同的確定性光柵化規則：頂點是原圖像素中心座標；小數頂點以 `floor(v+0.5)` 對齊最近整數中心；Pillow `ImageDraw.polygon` 填入內部及邊界像素。COCO 一個實例的多個多邊形取聯集。此規則在小區域有量化影響，與 pycocotools 的次像素光柵化不必完全相同，因此下述個案結果不稱為官方 COCO AP。

載入器核對原圖、官方輪廓檔與已覆核眼部檔的 SHA256、原圖尺寸、動物實例 ID、唯一左右眼標籤及人工確認狀態。草稿或遭修改而未更新來源紀錄的標註會被拒絕。

## 配對與評估公式

先以動物遮罩的 IoU 進行**最大總 IoU 的一對一配對**，不按陣列順序或顯示編號配對。原始兩圖個案及眼部回歸沿用固定 IoU≥0.1 門檻；第二版新增 body 集合以 IoU≥0.5 為主要門檻，另列 ≥0.1 補充結果。零重疊不能配對；未配對預測與漏掉的參考動物分別記為 false positive 與 missed reference。這是本專案個案配對規則，不是 COCO AP 的偵測協定。眼睛在動物配對後按解剖左右分別比較，不允許事後交換左右以取得較佳分數。

設預測與參考遮罩為 P、G：

$$
IoU=\frac{|P\cap G|}{|P\cup G|},\qquad
Dice=\frac{2|P\cap G|}{|P|+|G|}.
$$

兩個遮罩都空時，IoU／Dice 無法評分，輸出 `null`；只有預測為空且參考非空時，視為失敗，不灌入滿分。

眼部中心誤差：

$$
e_i=\|\hat c_i-c_i^{ref}\|_2.
$$

對 N 個可取得預測的距離個案，報告：

$$
MAE=\frac{1}{N}\sum_i|\hat d_i-d_i^{ref}|,\qquad
RMSE=\sqrt{\frac{1}{N}\sum_i(\hat d_i-d_i^{ref})^2}.
$$

$$
RelativeError_i(\%)=100\frac{|\hat d_i-d_i^{ref}|}{d_i^{ref}},\qquad
Coverage=\frac{N_{available}}{N_{expected}}.
$$

參考距離為零時，相對誤差為 `null`，另記錄這類個案數，避免除以零。MAE／RMSE 是條件於成功取得量測的誤差，**必須與 coverage 同時呈現**；所有預期量測，包括失敗項目，都保留於逐筆紀錄。分割亦同時提供可用預測的平均分數與全參考平均分數，後者將缺失預測計為零。沒有可評估個案時，平均值為 `null`。

## 驗證方式與保留測試規則

合成單元測試檢查已知質心、3–4–5 距離、縮放校正、空遮罩、缺眼、錯誤左右眼、非貪婪配對、動物順序反轉、零距離與缺失 coverage。檔案測試另檢查參考雜湊、未覆核草稿拒絕、原圖 RGB 身分、NPZ 禁止 pickle，以及保留測試的設定凍結檢查。

第一版實際資料為兩張貓圖片：555705 作為開發與展示，333772 作最終個案核對。兩圖在資料準備時均曾為標註而檢視，不是雙盲驗證。第二版因已用這兩圖診斷及選擇方法，將兩者明確列為已知開發／回歸案例，保留第一版原報告；另外加入固定 10 張 body 開發圖與 5 張 body 測試圖。新增資料沒有眼部參考標註，不能據此宣稱眼距的獨立泛化準確度。

評估指令只讀取已完成的 `result.json` 與 `masks.npz`，不載入模型或產生新預測。它將結果中的 `image_rgb_sha256` 與原圖解碼後的 RGB bytes 核對；這與 JPEG 檔案本身的 SHA256 不同。NPZ 一律以 `allow_pickle=False` 載入，所有遮罩尺寸必須與原圖一致。

對原始保留結果執行重評前，必須明確加上 `--allow-heldout`。原始 `configs/frozen_pipeline.json` 與 `results/` 中的預測、評估均保留，不因後續服務狀態修正而更新。程式先核對歷史來源快照中的設定、原始 freeze、八個來源檔案、模型清單、共用 data manifest 及已保存 result／NPZ／evaluation 的 SHA256，再打開影像與標註。這可檢查檔案與流程一致性，但不等同於對推論執行過程的密碼學證明。

### 歷史版本與離線重評

`baselines/frozen_v1/` 保存直接由原提交匯出的八個凍結來源檔案、套件初始化檔及三個原始設定檔。原始來源的位元組逐一符合原 freeze，沒有重新產生 freeze 來容納新程式。新增的 `baseline.json` 是**事後建立的歷史保存清單**，記錄來源 commit 與既有結果雜湊，不是新的測試前預先登記。

現行評估入口會為原始兩份結果自動選用此快照，也可明確指定：

```bash
python scripts/evaluate.py --prediction-dir results/development/555705 --image-id 555705 --source-root baselines/frozen_v1 --output outputs/rechecked-development.json
python scripts/evaluate.py --prediction-dir results/held_out/333772 --image-id 333772 --allow-heldout --source-root baselines/frozen_v1 --output outputs/rechecked-held-out.json
```

校驗通過後，評估在獨立套件命名空間載入快照中的 geometry、reference、evaluation；不使用現行版本的量測／評估實作，不載入模型、不執行推論。原始照片、標註與結果共用專案既有檔案，不另外複製。取得完整專案 ZIP 並備妥 NumPy、Pillow 的 Python 環境後即可離線重評，不需要 Git、模型權重或網路。新報告另記錄歷史來源、CLI 雜湊及 `historical_re_evaluation=true`、`new_blind_test=false`；量測指標應與原報告一致，追溯資訊則反映這次重評。

結果或遮罩檔只要與原保存紀錄不同，就不能通過歷史身分檢查，即使使用相同模型設定。修改來源快照、原 freeze、資料清單或原評估紀錄同樣會被拒絕。輸出必須寫到 `outputs/` 等新位置，不能覆寫保留的 `results/` 或 `baselines/`。新的開發圖推論可使用現行評估程式；已經看過的保留圖若再推論，屬於**已知案例回歸**，不能重新命名為新的盲測，也不接續寫入原始凍結成績。

兩張圖片只支持端到端示範與個案誤差分析，無法證明不同物種、角度、遮擋、光線或拍攝設備下的泛化能力。第二張眼部尤其小，少量像素的邊界差異就可能明顯改變 IoU 或質心。正式數據以各次實際執行的評估 JSON 與逐筆輸出為準，不以模型原論文的成績替代本專案量測。
