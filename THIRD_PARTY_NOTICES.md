# 第三方來源、授權與署名

本文件說明專案使用的資料、模型及工具來源。專案程式碼的授權不取代第三方照片、資料、模型或相依套件的授權；各上游的完整 LICENSE、NOTICE 與套件隨附聲明仍適用。模型版本、下載來源及檔案 SHA-256 記錄於 `configs/models.json`；資料來源與校驗值記錄於 `data/manifest.json`。

## COCO 資料與照片

本專案使用 [COCO 2017](https://cocodataset.org/#home) validation split 的兩張照片與對應 instance segmentation annotations。

第二版比較另加入 15 張未修改的多貓原始照片，來源、Flickr 連結、各圖授權與 SHA256 逐項保存在 [第二版資料清單](data/validation_v2/manifest.json)；固定選取規則見 [驗證規劃](docs/v2_protocol.md)。新增照片包含 CC BY-SA 2.0、CC BY-NC-SA 2.0 與 CC BY-NC-ND 2.0，不能一概視為程式碼或 COCO 標註的授權。此資料準備只保存原始照片及官方 body polygons，沒有新增或宣稱經人類覆核的眼部標註。新增圖片的測試產物以二值遮罩、座標及數值為主，不附加改畫原照片的疊圖。

- **COCO 官方標註**：COCO Consortium 提供，採 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本專案擷取所需圖片及動物標註為 `data/annotations/coco_instances.json`。依據為 [COCO 官方 Terms of Use 原始文件](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm)。
- **照片**：照片著作權不屬於 COCO Consortium，須遵守各張照片原有的 Flickr 授權。原始 COCO `images` / `licenses` 欄位已保留於上述 JSON；不能將 COCO 標註的 CC BY 4.0 套用到照片。
- **新增眼睛標註**：`eyes_555705_reviewed.json` 與 `eyes_333772_reviewed.json` 是本專案使用 AI 輔助製作、經使用者覆核的參考多邊形，不是 COCO 官方標註，也不是獨立盲測專家標註。

| COCO image ID | 原照片與 Flickr 來源 | 照片授權 | 含原照片的專案輸出 |
| --- | --- | --- | --- |
| `555705` | [COCO 原照片](http://images.cocodataset.org/val2017/000000555705.jpg)、[原 COCO metadata 保存的 Flickr 圖片連結](http://farm6.staticflickr.com/5266/5808419943_81314ba194_z.jpg)、[Flickr photo ID 5808419943](https://www.flickr.com/photo.gne?id=5808419943) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)（COCO license ID `5`） | `results/development/555705/overlay.png` 與使用此照片的裁切、縮放或標註預覽，保留 **CC BY-SA 2.0**。本專案對這些衍生圖片所做的新增內容亦以相同授權提供。 |
| `333772` | [COCO 原照片](http://images.cocodataset.org/val2017/000000333772.jpg)、[原 COCO metadata 保存的 Flickr 圖片連結](http://farm5.staticflickr.com/4038/4212612461_ca16f4e7fb_z.jpg)、[Flickr photo ID 4212612461](https://www.flickr.com/photo.gne?id=4212612461) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)（COCO license ID `4`） | `results/held_out/333772/overlay.png` 與使用此照片的裁切、縮放或標註預覽，保留 **CC BY 2.0**。本專案對這些衍生圖片所做的新增內容亦以相同授權提供。 |

**照片作者及標題**：提供給本專案的 COCO metadata 未包含原攝影者名稱或照片標題；本文件不臆造作者，也不將 COCO Consortium 當作攝影者。上表保留可追溯的原 Flickr 連結及 photo ID。若原 Flickr 頁面另提供作者、指定署名或其他原始聲明，重新發布者亦應一併保留；取得可核實資料時應補充此處。

**修改說明**：`data/images/` 保存下載的原照片。衍生視覺化在照片上加入動物／眼部遮罩色塊、輪廓、眼部質心、動物識別文字、量測線及數值；部分驗證預覽另有裁切或縮放。這些修改由本專案完成，不代表原作者或 COCO 認可本專案。重新發布含照片的輸出時，應保留此來源、授權連結與修改說明；對 `555705` 的衍生圖片須遵守 ShareAlike 條件。

## 模型與實作來源

| 元件 | 官方來源與本專案用途 | 授權說明 |
| --- | --- | --- |
| Torchvision Mask R-CNN ResNet-50 FPN | [官方模型文件](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html)；使用 COCO 預訓練權重取得動物 instance masks。權重檔為 [maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth)。 | Torchvision 程式碼採 [BSD 3-Clause](https://github.com/pytorch/vision/blob/v0.21.0/LICENSE)。上游另外說明 [預訓練權重可能受訓練資料及各模型條件約束](https://github.com/pytorch/vision/blob/v0.21.0/README.md#pre-trained-model-license)，因此本專案不把所有權重權利直接宣稱為 BSD。 |
| Torchvision Mask R-CNN ResNet-50 FPN v2 | [官方模型文件](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html)；第二版比較候選，使用 [官方 COCO 權重](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth)。 | 與上一列同屬 Torchvision；保留其程式碼與預訓練權重條件，完整 SHA256 列於模型清單。 |
| MMPose RTMPose-m / AP-10K | [RTMPose 官方專案](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)、[AP-10K 模型設定文件](https://github.com/open-mmlab/mmpose/blob/main/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose_ap10k.md)。使用 [官方 ONNX 發布檔](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip)估計左右眼關鍵點，作為自動分割提示。 | MMPose 專案採 [Apache 2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE)，另有 [第三方與例外授權清單](https://github.com/open-mmlab/mmpose/blob/main/LICENSES.md)。此處引用其官方模型發布來源及專案授權，並未聲稱專案授權能排除訓練照片的其他條件。專案自行實作所需的前處理與 SimCC 解碼，不捆綁整套 MMPose 執行環境。 |
| SAM 2.1 Hiera Tiny | [Meta SAM 2 官方專案](https://github.com/facebookresearch/sam2)、[sam2.1_hiera_tiny.pt 官方權重](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt)。使用 RTMPose 產生的點與程式產生的框提示分割眼部。使用的程式版本固定於 `requirements.txt`。 | 官方 [License 說明](https://github.com/facebookresearch/sam2#license)明確將模型 checkpoints 與訓練／示範程式碼列為 [Apache 2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE)。本專案未捆綁上游示範介面的字型素材。 |
| AP-10K | [官方 AP-10K 資料集專案](https://github.com/AlexTheBad/AP-10K)；這是上述動物姿態模型的上游訓練資料來源之一。本專案不重新發布 AP-10K 資料集。 | 上游 [LICENSE](https://github.com/AlexTheBad/AP-10K/blob/main/LICENSE)採 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。這不代表模型其他預訓練資料也具有相同授權。 |

模型權重透過官方下載位址取得。下載腳本與版本校驗值不構成對權重、訓練資料或第三方照片的額外授權。Apache 2.0 元件的再散布應保留其 LICENSE 與適用的 NOTICE；其他元件亦須保留上游要求的著作權及授權聲明。

## 第二版頭部引導與重疊實例分割

- **Grounding DINO Tiny**：使用 [IDEA Research 官方模型](https://huggingface.co/IDEA-Research/grounding-dino-tiny)，revision 固定為 `a2bb814dd30d776dcf7e30523b00659f4f141c71`。模型卡標示 Apache 2.0；[官方實作與 LICENSE](https://github.com/IDEA-Research/GroundingDINO) 保留其上游條款。本專案以固定文字 `cat head.` 取得頭框，未使用人工座標。模型、tokenizer 與設定共八個檔案逐一記錄 SHA256。
- **SAM 2.1 Hiera Large**：使用 [官方 Large 權重](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt)，只在需要拆分多頭融合輪廓時啟用。與 Tiny 同屬 Meta SAM 2 的 Apache 2.0 授權。研究比較另下載官方 Base Plus，但它不是正式執行所需權重，不隨專案散布。
- **Hugging Face Transformers、Hub、Tokenizers、Safetensors**：固定版本列於 `requirements.txt`；保留各套件隨附授權。[Transformers](https://github.com/huggingface/transformers/blob/v4.57.3/LICENSE)、[Hub](https://github.com/huggingface/huggingface_hub/blob/v0.36.0/LICENSE)、[Tokenizers](https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE)、[Safetensors](https://github.com/huggingface/safetensors/blob/v0.7.0/LICENSE) 的程式碼採 Apache 2.0。

第二版 `results/v2/known_cases/` 中含原照片的疊圖沿用上表各自的照片授權與修改說明。原始權重不納入 Git 或提交 ZIP，安裝時從固定官方網址下載及驗證。

## Python 相依套件與資料準備工具

以下摘要依本專案環境已安裝套件的授權 metadata 及上游授權文件整理；實際版本由 requirements 與執行環境紀錄確認。這不是全部間接相依套件的完整法律清單；binary wheels 內的原生函式庫及第三方聲明仍適用，不應移除套件隨附的授權檔。

| 套件 | 上游授權來源 |
| --- | --- |
| PyTorch | [BSD 3-Clause 與隨附第三方聲明](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE) |
| NumPy | [BSD 3-Clause 及隨附其他授權](https://github.com/numpy/numpy/blob/main/LICENSE.txt)；安裝套件的 SPDX metadata 另列 `0BSD`、`MIT`、`Zlib`、`CC0-1.0`。 |
| Pillow | [MIT-CMU](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| OpenCV Python headless | [Apache 2.0 與隨附第三方條件](https://github.com/opencv/opencv-python/blob/master/LICENSE.txt) |
| ONNX Runtime | [MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| FastAPI | [MIT](https://github.com/fastapi/fastapi/blob/master/LICENSE) |
| Uvicorn | [BSD 3-Clause](https://github.com/Kludex/uvicorn/blob/main/LICENSE.md) |
| python-multipart | [Apache 2.0](https://github.com/Kludex/python-multipart/blob/master/LICENSE.txt) |
| python-dotenv | [BSD 3-Clause](https://github.com/theskumar/python-dotenv/blob/main/LICENSE) |
| Hydra | [MIT](https://github.com/facebookresearch/hydra/blob/main/LICENSE) |
| iopath | [MIT](https://github.com/facebookresearch/iopath/blob/main/LICENSE) |
| tqdm | [MPL 2.0 / MIT，依上游檔案適用](https://github.com/tqdm/tqdm/blob/master/LICENCE) |

資料準備階段使用 [VGG Image Annotator (VIA) 2.0.12](https://www.robots.ox.ac.uk/~vgg/software/via/)，著作權為 © 2016–2021 Abhishek Dutta、Visual Geometry Group, Oxford University 與 VIA Contributors，採 BSD 2-Clause 條款。它不是部署 API 的執行期需求；若另行散布該工具，應保留下載包內完整授權檔。
