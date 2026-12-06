# 🚗 Car License Plate Detection & Recognition — PP-OCRv5 & PP-OCRv4

End-to-end training and inference pipelines for **Indian Car License Plate Detection & Recognition** using **PaddleOCR (PPOCR) v5** and **PPOCR v4** (`CPU-ready` for both Google Colab and local execution).

---

## 📁 Project Structure

```text
.
├── PPOCR_License_Plate_Training.ipynb     # Training, evaluation, visualization & export pipeline
├── PPOCR_License_Plate_Inference.ipynb    # End-to-end detection + recognition, batch stats & error analysis
├── Dataset/                               # 1,044 vehicle images + 1,043 Pascal VOC .xml annotations
├── computer_vision_assignment/            # Original assignment brief and reference instructions
└── README.md                              # Project documentation and setup guide
```

> Both notebooks are **100% self-contained**: they do not rely on pre-existing local virtual environments, cloned repositories, or intermediate build directories. Any required dependencies (`paddlepaddle`, `paddleocr`, `PaddleOCR` repo, pretrained checkpoints) are automatically resolved at runtime.

---

## 📊 Dataset & Google Drive Source

- **Dataset Link**: [Google Drive Dataset Folder](https://drive.google.com/drive/folders/1Io0e176mbHeop_9zxe5XHHMzKfGQx03v?usp=drive_link)
- **Raw Contents**: `1,044` vehicle images (`.jpg`, `.jpeg`, `.png`) and `1,043` Pascal VOC `.xml` files containing license plate bounding boxes (`xmin, ymin, xmax, ymax`) and ground-truth text labels.
- **Data Cleaning & Deduplication**:
  - Removed `MH5.xml` (missing image file) and non-plate metadata labels (`'Devanagri'`, `'blur'`).
  - Deduplicated identical images via MD5 hashing to prevent train/validation leakage, yielding **993 clean unique license plates**.
- **Split & Format**: Deterministic **80% training (`794` plates) / 20% validation (`199` plates)** exported in PaddleOCR text recognition format (`image_path\tlabel`).

> **Google Colab Dataset Note (>50 Files)**: Both notebooks automatically check for `./Dataset` locally and, if missing, download from the Google Drive link above. Because Google Drive restricts anonymous `gdown --folder` downloads on unzipped public folders to 50 files, either:
> 1. Upload `Dataset.zip` inside the shared Drive folder (both notebooks auto-extract `.zip` archives), **or**
> 2. Click **Add shortcut to Drive** on the shared folder — the notebooks automatically fall back to `google.colab.drive.mount('/content/drive')` if fewer than 100 XMLs are fetched via `gdown`.

---

## ⚙️ Running on Google Colab (CPU-Only)

Both notebooks are configured to run **exclusively on CPU** (`USE_GPU = False`, `device='cpu'`, `enable_mkldnn=False`) using the lightweight mobile architectures (`PP-OCRv5_mobile_rec` and `PP-OCRv4_mobile_rec`):

1. Upload `PPOCR_License_Plate_Training.ipynb` and/or `PPOCR_License_Plate_Inference.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Keep the default **CPU** runtime (no GPU required).
3. Run **PPOCR_License_Plate_Training.ipynb** top-to-bottom (`Runtime -> Run all`) to:
   - Install `paddlepaddle` (CPU) and `paddleocr>=3.0.0`.
   - Download `PaddleOCR` repo and prepare the dataset & 80/20 splits.
   - Download official `PP-OCRv5_mobile_rec` and `PP-OCRv4_mobile_rec` pretrained checkpoints.
   - Benchmark zero-shot baselines, fine-tune both models (frozen `PPLCNetV3` backbone with preserved BatchNorm eval stats + trainable `SVTR` neck & `MultiHead`), plot loss/accuracy curves, evaluate on all `199` validation plates, and export static inference models to `inference/PP-OCRv5_plate_rec` & `inference/PP-OCRv4_plate_rec`.
4. Run **PPOCR_License_Plate_Inference.ipynb** top-to-bottom:
   - Automatically loads the exported fine-tuned weights from `inference/` (or falls back gracefully to official pretrained `PP-OCRv5_mobile_rec` / `PP-OCRv4_mobile_rec` if run standalone in a separate session).
   - Pairs recognition models with `PP-OCRv5_mobile_det` / `PP-OCRv4_mobile_det` for full-image vehicle bounding box detection, annotated visualizations, side-by-side comparison, batch evaluation, and error analysis.

---

## 📈 Observed Results Summary (CPU Execution)

### Recognition Evaluation (`tools/eval.py` on 199 Validation Plates)

| Model | Stage | Exact Match Acc (%) | Norm Edit Dis (%) | Eval FPS (CPU) |
|---|---|---:|---:|---:|
| **PP-OCRv5** (`PP-OCRv5_mobile_rec`) | Pre-trained (Zero-Shot) | 60.42% | 90.41% | 1.64 |
| **PP-OCRv5** (`PP-OCRv5_mobile_rec`) | **Fine-Tuned** | **65.62%** | **92.06%** | 1.67 |
| **PP-OCRv4** (`PP-OCRv4_mobile_rec`) | Pre-trained (Zero-Shot) | 63.54% | 92.35% | 1.44 |
| **PP-OCRv4** (`PP-OCRv4_mobile_rec`) | **Fine-Tuned** | **71.87%** | **93.32%** | 1.46 |

### End-to-End & Batch Inference Benchmark

| Model | E2E Exact Acc (`n=50`) | Det Recall@0.5 | Mean IoU | E2E Avg Latency | Crop Exact Acc (`n=199`) | Crop Char Acc (`1-CER`) |
|---|---:|---:|---:|---:|---:|---:|
| **PP-OCRv5** | **80.00%** | **96.00%** | **0.782** | 528.5 ms | 67.84% | 92.63% |
| **PP-OCRv4** | 76.00% | 80.00% | 0.617 | 518.8 ms | **74.87%** | **93.97%** |

### Key Insights
- **End-to-End Advantage (PP-OCRv5)**: On full vehicle images (`n=50`), `PP-OCRv5` achieved higher end-to-end accuracy (`80.00%` vs `76.00%`) driven by stronger plate localization from `PP-OCRv5_mobile_det` (`96.00%` Recall@0.5 vs `80.00%`).
- **Crop Recognition Advantage (PP-OCRv4)**: On isolated license plate crops (`n=199`), fine-tuned `PP-OCRv4_mobile_rec` (6,623-char vocabulary) converged faster and outperformed `PP-OCRv5_mobile_rec` (18,383-char vocabulary) on exact plate match (`74.87%` vs `67.84%`).
- **Primary Error Modes**: Two-line square plates (`aspect_ratio < 2.0`), detector misses on oblique/low-res vehicles, and visually similar character pairs (`0/O`, `1/I`, `8/B`, `5/S`).
