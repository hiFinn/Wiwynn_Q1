# 原始凍結版本：只供歷史重評

此目錄保存第一次保留圖評估使用的程式與設定。12 個原始檔案直接由 Git commit `02e7b2142e5be715306f6d1db530ba4883e78ad5` 的物件內容匯出；其中 8 個來源檔案、pipeline 設定及模型清單均逐一符合原始 `configs/frozen_pipeline.json` 的 SHA256。原始凍結紀錄也保持原位元組不變。

`baseline.json` 是事後建立的歷史保存清單，記錄原始來源 commit、凍結紀錄與既有結果的雜湊。它不是另一次測試前的預先登記，也不代表新的盲測。照片、參考標註及既有結果共用專案根目錄的 `data/` 與 `results/`，沒有複製進此快照。

從專案根目錄使用目前的評估入口：

```bash
python scripts/evaluate.py --prediction-dir results/development/555705 --image-id 555705 --output outputs/rechecked-development.json
python scripts/evaluate.py --prediction-dir results/held_out/333772 --image-id 333772 --allow-heldout --output outputs/rechecked-held-out.json
```

上述原始結果會自動選用本快照；也可明確加入 `--source-root baselines/frozen_v1`。評估程式先核對快照、原始 freeze、共用 data manifest、原有 result／NPZ 與原評估紀錄的雜湊，才載入此目錄已驗證的 geometry、reference、evaluation 模組。它不載入模型、不重新推論，也不需要 Git 或網路；只需已安裝 NumPy、Pillow 的 Python 環境及完整專案 ZIP。

不要直接執行此快照中的舊 CLI／服務。它們是歷史來源證據，沒有另外維護的部署入口。新服務即使沒有更動模型參數，只要新結果檔案不同，也不能冒充原始保留測試。後續對已看過的 333772 圖片執行推論屬於已知案例回歸，不是新的盲測。

重評輸出必須另存到 `outputs/` 等位置；原始 `results/`、這份快照及原始凍結紀錄不應覆寫。
