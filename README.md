# Drone-Based AI Vision for Crop Disease Classification

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00)
![Models](https://img.shields.io/badge/models-MobileNetV2%20%7C%20EfficientNetB0%20%7C%20ResNet50%20%7C%20CustomCNN-blue)
![Task](https://img.shields.io/badge/task-22--class%20classification-green)

A benchmarking study for an agricultural drone vision module. Five image classifiers are
trained and compared on a 22-class crop pest and disease dataset, with accuracy, F1,
inference latency, model size, confusion matrices, and sample predictions.

> **Best result:** MobileNetV2 — **76.7% top-1**, **98.5% top-5**, **0.757 F1**, 2.49 ms
> inference, 10.9 MB.

---

## Dataset

**CCMT Dataset — Augmented** (22 classes, 224×224 training pipeline):

| Crop | Classes |
|------|---------|
| Cashew | anthracnose, gumosis, healthy, leaf miner, red rust |
| Cassava | bacterial blight, brown spot, green mite, healthy, mosaic |
| Maize | fall armyworm, grasshopper, healthy, leaf beetle, leaf blight, leaf spot, streak virus |
| Tomato | healthy, leaf blight, leaf curl, septoria leaf spot, verticillium wilt |

The notebook expects the dataset under `Dataset/train` and `Dataset/test`. It is not
committed to this repository.

## Models compared

| Model | Top-1 | Top-5 | F1 | Inference (ms) | Size (MB) |
|-------|-------|-------|----|----------------|-----------|
| **MobileNetV2** | **0.767** | **0.985** | **0.757** | 2.49 | 10.9 |
| CustomCNN | 0.724 | 0.956 | 0.718 | 2.14 | 508.2 |
| ResNet50 fine-tuned | 0.576 | 0.917 | 0.543 | 2.24 | 222.8 |
| ResNet50 | 0.148 | 0.490 | 0.051 | 2.50 | 93.4 |
| EfficientNetB0 | 0.094 | 0.377 | 0.008 | 6.51 | 17.8 |

> EfficientNetB0 was trained at 400×400 while the rest used 224×224; its low score
> reflects an unresolved training/evaluation mismatch and is kept for transparency.

## What is in the notebook

`koli-aracv.ipynb` covers the full experiment:

1. Dataset download, structure checks, and train/test split.
2. Transfer-learning heads for MobileNetV2, EfficientNetB0, and ResNet50.
3. Fine-tuning the last 50 ResNet50 layers.
4. A from-scratch CustomCNN baseline.
5. Training curves, confusion matrices, and classification reports.
6. Unified evaluation with top-k accuracy, F1, latency, and model-size benchmarks.
7. Prediction galleries and comparison charts saved to `comparison_results/`.

## Results assets

```
comparison_results/
├── comparison_summary.csv          # metrics for all five models
├── accuracy_comparison_chart.png
├── accuracy_vs_model_size.png
├── speed_vs_accuracy.png
├── macro_metrics_radar.png
├── <Model>_Correct_predictions.png
├── <Model>_Incorrect_predictions.png
└── <Model>_per_class_accuracy.csv
```

## Run it

The notebook was developed for Google Colab/Kaggle with a GPU.

```bash
pip install tensorflow opencv-python pandas matplotlib scikit-learn seaborn split-folders
jupyter notebook koli-aracv.ipynb
```

Update `PROJECT_DIR`, `DATASET_DIR`, and the dataset download cell for your environment.
The evaluation section expects the trained `.h5` checkpoints in the working directory.

## Takeaways

- A lightweight MobileNetV2 head gives the best accuracy/size trade-off for edge or
  drone deployment.
- The CustomCNN reaches similar accuracy but is ~47× larger, which rules it out for
  embedded hardware.
- Fine-tuning helps ResNet50 substantially (14.8% → 57.6% top-1) but it remains behind
  MobileNetV2 on this dataset.

## Author

**Rohini Koli** — robotics, computer vision, and AI engineering.

- GitHub: [@Rohini341999](https://github.com/Rohini341999)

## Note

This repository accompanies an academic assignment. The dataset belongs to its original
authors; check its license before reuse.
