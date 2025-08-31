**Overview**
This repository contains a Jupyter notebook implementing a hybrid time–frequency model with **Joint Embedding Predictive Architecture (JEPA)** pretraining for rolling-element bearing fault diagnosis. The method fuses a 1D CNN time branch and a 2D CNN spectrogram branch, then fine-tunes a classifier on grouped, leakage-free splits of the **CWRU** dataset.

**Key features**
- Hybrid encoder: raw vibration (time) + STFT spectrogram (frequency)
- Self-supervised JEPA objective (cosine regression + InfoNCE)
- Leakage-free grouping at file/condition level
- Strong results on grouped test: ~95.8% accuracy, ~95.5% macro-F1

**Requirements**
Python ≥ 3.9
PyTorch ≥ 2.1
NumPy, SciPy, scikit-learn, matplotlib, librosa (or torchaudio), tqdm, pandas

**Data**
Download the Case Western Reserve University (CWRU) bearing data from the official site or Kaggle mirror. Place .mat files under data/CMRU/.
The notebook includes a dynamic loader that detects DE_time / FE_time / BA_time / RPM keys and builds windows (W=2048, H=2048), resampling to 12 kHz when needed.

**Run**
Open the notebook locally or in Colab:
Execute the preprocessing cells (resample, z-score, segment).
Run JEPA pretraining on unlabeled windows.
Run supervised fine-tuning on grouped train/val.
Evaluate on grouped test (confusion matrix, per-class P/R/F1).

**Results (Grouped Test)**
Accuracy: 95.8%
Macro-F1: 95.5%
Robust on minority class (inner), near-perfect for normal and outer.
Note: Reproducibility across runs is affected by GPU nondeterminism and data loader randomness. Set seeds for stable comparisons.
