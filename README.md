# Tomato Leaf Disease Detector

**Live web app:** https://tomato-leaf-disease-detector-one.vercel.app

## Problem
Tomato leaf diseases reduce crop yield. This app predicts the disease from a photo of one leaf.

## Data
Tomato images from the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset): 10 classes, split 70% train, 15% validation, 15% test.

## Method
- Baseline: small CNN
- Final model: MobileNetV3-Small (transfer learning)
- Tuning: Optuna, 5 trials
- Tracking: MLflow
- Deployment: ONNX Runtime Web on Vercel

## Results
| Model | Accuracy |
|---|---|
| Baseline CNN (validation) | about 64% |
| MobileNetV3 (test) | 95.0% |

## Files
- `Project3_Tomato.ipynb`: training notebook (Colab T4 GPU)
- `train_laptop.py`: small laptop training demo
- `index.html`, `model.onnx`, `classes.json`: web app

## Run locally
Run `python -m http.server 8000` and open http://localhost:8000

## Limitations
The model was trained on plain-background photos, so it is less reliable on field photos.
