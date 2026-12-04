# 第二版比較紀錄

這些 JSON 是開發過程的原始摘要副本，包含失敗與未採用方案；不是正式模型在新測試集的成績。既有 555705 與 333772 均已知。`v2_diagnosis.json` 中使用參考身體或眼睛的 oracle 診斷明確標示，不能列入全自動成績。

| 檔案 | 比較用途 |
|---|---|
| `v2_diagnosis.json` | 分離 detector、pose、眼部分割失敗；含 oracle 診斷 |
| `v2_body_baseline.json` | 僅改 Mask R-CNN v2，第二張仍只有一個實例 |
| `development_body_v1.json`、`development_body_v2.json` | 固定十張新增 body 開發圖的 detector 比較 |
| `grounding_dino_probe.json`、`grounding_head_face.json` | 固定文字對象／頭部／臉部候選比較 |
| `grounded_head_pipeline.json` | 八個頭框、背景、翻轉組合的有界比較 |
| `grounded_head_consistent.json`、`grounded_head_unambiguous.json` | Tiny 身體分割的提示一致性與模糊外框拒絕 |
| `grounded_body_partition.json` | logits、watershed、幾何控制；未採用 |
| `body_sam_base_plus.json`、`body_sam_large.json` | 固定眼部路徑下比較較大的身體 SAM |

早期 Grounding 實驗在隔離的 `.cache/grounding_runtime` 中執行；正式程式改用 `requirements.txt` 的固定套件。提交的研究入口已改成固定模型 revision、固定原版設定，不會因正式預設升級而改變其基準。歷史摘要所記的原始 script SHA／時間保持原樣，不宣稱等於清理後入口的 SHA。

完整中間 logits、候選遮罩及各步快取保留在開發機 `outputs/`，未全部納入 Git。正式方案的兩圖遮罩、逐筆距離、評估和新 body 測試證據另保存於 `results/v2/`。原始第一版資料與結果仍在 `baselines/frozen_v1/`、`results/development/`、`results/held_out/`。
