English | [Tiếng Việt](README.vi.md)

[Notebook](Regional_diagnosis_based_on_X_ray.ipynb) · [Method details (Vietnamese)](docs/PHUONG-PHAP.md) · [Paper source](overleaf_paper/main.tex)

# Chest X-ray Detection and Segmentation

> **Find the abnormal regions, then outline the collapsed lung.** YOLO11 locates four groups of findings, and U-Net++ segments pneumothorax pixel by pixel.

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/Detection-YOLO11-00b8d9)
![U-Net++](https://img.shields.io/badge/Segmentation-U--Net%2B%2B-blue)
![FastAPI](https://img.shields.io/badge/Demo-FastAPI-009688)
![Research only](https://img.shields.io/badge/Use-research%20only-red)

![Expert labels, two detector branches and the fused result on one X-ray](overleaf_paper/figures/fig_ensemble_quad_case1.png)

> **Research only.** This is not a medical device and must not be used to diagnose or treat patients.

---

## Overview

Large structures such as an enlarged heart suit bounding boxes. A pneumothorax is a thin sliver along the lung edge, where a box says very little. This project uses a different model for each job and shows the results together in a small web viewer.

```
Chest X-ray
  → YOLO11: boxes for heart, aorta, pleura and lung opacity
  → U-Net++: pneumothorax mask
  → Heart-to-chest ratio and affected area, estimated from both
  → Overlay and structured summary in the browser
```

---

## Results

Measured on held-out test images. The outputs are saved in the notebook.

| Model | Test set | Result |
| --- | --- | --- |
| U-Net++ with SE-ResNeXt-50 | SIIM-ACR, 1,205 images | **84.4% Dice**, 82.2% IoU |
| YOLO11m baseline at 640 px | VinDr-CXR, 482 images | 63.7% mAP@50 |
| YOLO11l + YOLO11m, fused | VinDr-CXR, 482 images | **64.2% mAP@50** |

| Finding | Test boxes | AP@50, fused model |
| --- | ---: | ---: |
| Cardiomegaly | 281 | 91.9% |
| Aortic enlargement | 300 | 87.1% |
| Pleural pathology | 242 | 39.8% |
| Parenchymal opacity | 710 | 38.1% |

**How to read this:** the models do well on the heart and aorta and are weak on small, faint findings. Fusing two detectors raises mAP@50 by only 0.5 points. It does raise maximum recall from 63% to 90%, at a very low confidence threshold that also lets in more false alarms.

![Pneumothorax: X-ray, expert mask, predicted mask and error map](overleaf_paper/figures/fig_unet_test_case_1.png)

---

## Features

- **Expert labels merged, not discarded**: Weighted Boxes Fusion combines overlapping boxes from several radiologists, reducing 29,353 boxes to 15,654
- **Loss tuned for thin regions**: Focal and Tversky losses are combined, with missed pixels penalised more
- **Two detector scales**: 1024 px for large structures and 1280 px for small ones
- **Reproducible splits**: the train, validation and test lists are in `data_splits/`
- **Web viewer** with overlays, five sample cases and image upload

---

## Installation

You need Python 3.10 or later and about 260 MB for the model weights.

**1. Get the code and create the environment**

```bash
git clone https://github.com/jtuongdang/yolo-unet-cxr-segmentation.git
cd yolo-unet-cxr-segmentation/pneumothorax-ai-service
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
```

**2. Download the weights**

```bash
mkdir -p weights
curl -L -o weights/best_unet_plus_plus.pth \
  https://huggingface.co/JTuong/EDAMachineLearningUNet/resolve/main/best_unet_plus_plus.pth
curl -L -o weights/best_B_m1280.pt \
  https://media.githubusercontent.com/media/jtuongdang/clinic_desktop/main/ai-services/cxr-pneumoai/weights/best_B_m1280.pt
```

**3. Start the viewer**

```bash
./run.sh
```

Open <http://localhost:8000> and pick a sample case, or upload an image. <http://localhost:8000/health> shows whether both models loaded.

> `run.sh` listens on every network interface. On a shared network, run `./venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000` instead.

The viewer runs one detector, YOLO11m at 1280 px. The fused model in the results table is in the notebook.

---

## Training

Open [the notebook](Regional_diagnosis_based_on_X_ray.ipynb) in Jupyter, Colab or Kaggle. It covers data preparation, training and evaluation for both models. The datasets are not included; get them from their owners:

- [SIIM-ACR Pneumothorax Segmentation](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation)
- [VinBigData Chest X-ray Abnormalities Detection](https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection)

---

## File structure

```
yolo-unet-cxr-segmentation/
├── Regional_diagnosis_based_on_X_ray.ipynb   # Training and evaluation
├── pneumothorax-ai-service/                  # FastAPI viewer and sample images
├── configs/                                  # Dataset configuration for YOLO
├── data_splits/                              # Train, validation and test lists
├── metrics/                                  # Baseline metrics and training log
├── overleaf_paper/                           # LaTeX paper and figures
└── docs/                                     # Method details
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Virtual environment 'venv' not found` | `run.sh` does not create it | Do step 1 first |
| `/health` shows a model as not loaded | A weights file is missing or incomplete | Repeat step 2; expect about 213 MB and 41 MB |
| The first analysis is slow | Models are loading, or you are on CPU | Wait for it to finish; later runs are faster |

---

## Acknowledgements

- **Data**: VinDr-CXR (Nguyen et al., 2022) and SIIM-ACR Pneumothorax Segmentation (2019)
- **Methods**: UNet++ (Zhou et al., 2018), scSE attention (Roy et al., 2018), Weighted Boxes Fusion (Solovyev et al., 2021) and Ultralytics YOLO11

## License

Copyright © 2026 J Tuong. Licensed under the [GNU Affero General Public License v3.0](LICENSE). Third-party components keep their own licenses, listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

If you share a modified version, or let others use one over a network, you must offer them its source code under the same license.

X-ray images in this repository come from the datasets above and are not covered by the AGPL; their owners' terms apply.
