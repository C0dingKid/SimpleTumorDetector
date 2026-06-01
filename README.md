# SimpleTumorDetector

A YOLO11-based lung tumor detector. Given a 2D axial chest CT slice, the model
draws a bounding box around any tumor(s) it finds.

Trained on UC Irvine's HPC3 cluster (`free-gpu` partition, Tesla A30) in under
two minutes of GPU time.

## Results

| Metric              | Value  |
| ------------------- | ------ |
| mAP@0.5             | 0.934  |
| mAP@0.5–0.95        | 0.457  |
| Precision           | 0.902  |
| Recall              | 0.913  |
| Best epoch          | 44     |
| Total epochs        | 74 (early-stopped, patience=30) |
| Training time       | ~75 s on NVIDIA A30 |

Comparable to the YOLOv8 baseline reported on the same dataset in
[Vakili et al., IntechOpen 2024](https://www.intechopen.com/chapters/1207301).

Training curves, confusion matrix, and sample predictions are in [`results/`](results/).

## Dataset

[Lung Cancer Object Detection Dataset](https://universe.roboflow.com/yolo-usyrb/lung-cancer-qmdnh-kps7i)
by Roboflow user `yolo-usyrb`, license CC BY 4.0.

- 2,383 axial chest CT slices, 416×416
- Single class: `cancer`
- Train / val / test: 2,167 / 216 / 22
- Annotations: YOLO-format bounding boxes (one per nodule)

Caveats: community-curated labels (not radiologist-adjudicated); small test set
makes reported test numbers noisy. For a publication-grade follow-up, see
[LUNA16](https://luna16.grand-challenge.org/) (LIDC-IDRI-derived, four-radiologist
consensus, 888 3D CT volumes).

## Repository layout

```
SimpleTumorDetector/
├── train.py                      Ultralytics training wrapper
├── infer.py                      Single-image inference
├── requirements.txt              Python deps
├── scripts/
│   └── download_dataset.py       Roboflow API downloader
├── slurm/
│   ├── setup_env.sh              One-time HPC3 conda env setup
│   └── train.sbatch              Slurm job submission
├── models/
│   └── best.pt                   Trained YOLO11n checkpoint (~5.5 MB)
└── results/                      Training curves & sample predictions
```

## Quickstart — inference only

If you just want to try the trained model on an image:

```bash
pip install ultralytics opencv-python-headless
python infer.py --weights models/best.pt --image <your_ct_slice.jpg> --out pred.png --device cpu
```

The annotated image (with bounding box + confidence) is written to `pred.png`.

## Reproduce from scratch on UCI HPC3

Tested on HPC3 with `anaconda/2024.06` and `cuda/12.2.0`. Adapt module versions
to your cluster as needed.

```bash
# 1. Get the code on HPC3
git clone https://github.com/<your-username>/SimpleTumorDetector.git
cd SimpleTumorDetector

# 2. One-time env setup (login node, ~10 min — installs PyTorch)
bash slurm/setup_env.sh

# 3. Download the dataset (requires a free Roboflow API key)
module load anaconda/2024.06 cuda/12.2.0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate tumor-yolo
export ROBOFLOW_API_KEY=<your_key>
python scripts/download_dataset.py
sed -i 's|\.\./||g' data/Lung-Cancer-1/data.yaml  # fix Roboflow's relative paths

# 4. Submit training to free-gpu
sbatch slurm/train.sbatch

# 5. Watch progress
squeue -u $USER
tail -f logs/tumor-yolo-<jobid>.out
```

Training runs for up to 100 epochs with early stopping (patience 30). On an A30
it finishes in ~1–2 minutes; on slower GPUs allow 10–20 minutes.

## Configuration

`train.py` accepts CLI flags so you can sweep without editing code:

```bash
python train.py --model yolo11s.pt --imgsz 640 --epochs 200 --batch 32
```

Most useful knobs:
- `--model` — `yolo11n.pt` (default, 2.6M params) → `yolo11s.pt` / `m` / `l` / `x`
- `--imgsz` — input resolution; 640 typically tightens box localization vs 416
- `--epochs`, `--batch`, `--patience` — standard

`slurm/train.sbatch` reads matching `MODEL`, `EPOCHS`, `BATCH`, `IMGSZ` env vars,
so you can launch a sweep without editing the script.

## Known limitations & next steps

- **Single class.** This model only detects "tumor"; it does not distinguish
  tumor types or sub-classify benign vs. malignant.
- **Loose boxes.** Gap between mAP50 (0.934) and mAP50-95 (0.457) shows the
  model knows *where* tumors are but the box edges drift. `yolo11s --imgsz 640`
  would likely tighten this.
- **Small test set (22 images).** Reported test numbers have meaningful variance;
  k-fold cross-validation would give a more honest estimate.
- **Distribution shift.** Trained on a single dataset's CT acquisition style;
  generalization to other scanners / windowing settings is untested.
- **Not 3D.** The model sees individual slices, not whole CT volumes. LUNA16
  would be the upgrade path.

## License

Code: MIT.
Dataset: CC BY 4.0 (see [Roboflow page](https://universe.roboflow.com/yolo-usyrb/lung-cancer-qmdnh-kps7i)).
Model weights: released under MIT alongside the code.

> ⚠️ **Not for clinical use.** This is a learning project, not a medical device.
