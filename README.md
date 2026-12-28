# Sistem-Deteksi-Coil-Bara-Api-Obat-Nyamuk-Bakar-berbasis-Yolo11n-CBAM-FFN
Lightweight YOLO11-based detector (CBAM + FFN) for ember &amp; coil detection on CCTV — lighter than YOLOv8n (2.73M vs 3.01M params), with duplicate/leakage filtered augmentation and two-stage pretrained transfer.

## Dataset

Dataset yang digunakan untuk melatih model ini tersedia di Kaggle:
- **Link Dataset:** [Coil Detection Dataset (Kaggle)](https://www.kaggle.com/datasets/diosetiawan22/coildetection)
- **Path di Kaggle Notebook:** `/kaggle/input/datasets/diosetiawan22/coildetection`

### Kelas Objek
- `0`: Bara Api Coil (kelas minoritas)
- `1`: Coil

### Cara Menggunakan
1. **Di Kaggle Notebook:** Klik **+ Add Input** → cari `coildetection` (oleh `diosetiawan22`) → dataset akan terpasang di `/kaggle/input/datasets/diosetiawan22/coildetection`.
2. **Di Komputer Lokal (via Kaggle CLI):**
   ```bash
   kaggle datasets download -d diosetiawan22/coildetection
   unzip coildetection.zip -d ./dataset
   ```
