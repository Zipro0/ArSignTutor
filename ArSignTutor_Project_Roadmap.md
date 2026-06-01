# ArSignTutor — Arabic Sign Language Recognition
## Project Roadmap (Full Version)

---

## 1) Final Project Idea

**Arabic Sign Language Recognition Using Transfer Learning (MobileNetV2) + Real-Time Hand Tracking (MediaPipe)**

**Goal:**
Build an interactive deep learning system capable of recognizing Arabic Sign Language (ArASL) letters
in real-time via webcam, using MobileNetV2 fine-tuned on the ArASL 54K dataset, with MediaPipe for
hand landmark detection, and a gamified Streamlit interface for interactive learning.

---

## 2) Development Workflow

The project workflow uses:
- Local Machine (VS Code) for coding and organization
- Kaggle GPU for training and heavy computation
- Overleaf for academic documentation and final report writing
- TensorBoard for training monitoring
- Git for version control

---

## 3) Tools and Technologies

- Python
- PyTorch + Torchvision
- MediaPipe (Hand Landmark Detection)
- OpenCV
- Albumentations (Advanced Data Augmentation)
- NumPy
- Pandas
- Matplotlib + Seaborn
- Scikit-learn
- Streamlit + streamlit-webrtc
- TensorBoard
- ONNX + ONNXRuntime (Model Export)
- Kaggle GPU
- Overleaf + LaTeX
- VS Code

---

## 4) Professional Project Structure

```
ArSignTutor3/
├── config.py                         # Single source of truth for all settings
├── app.py                            # Streamlit WebRTC application
├── requirements.txt
├── hand_landmarker.task              # MediaPipe hand model (auto-downloaded)
├── models/
│   ├── best_model.pth                # Best PyTorch checkpoint
│   └── best_model.onnx               # Exported ONNX model (faster inference)
├── dataset/
│   ├── raw/                          # Original ArASL 54K dataset
│   └── processed_dataset/
│       ├── train/                    # 70%
│       ├── val/                      # 15%
│       └── test/                     # 15%
├── outputs/
│   ├── figures/
│   ├── reports/
│   ├── checkpoints/
│   └── tensorboard_logs/
└── src/
    ├── model.py                      # MobileNetV2 architecture
    ├── dataloader.py                 # PyTorch DataLoader
    ├── check_model.py
    ├── check_dataloader.py
    ├── preprocessing/
    │   ├── transforms.py             # Albumentations augmentation pipeline
    │   ├── split_dataset.py
    │   ├── dataset_analysis.py
    │   ├── visualize_augmentation.py
    │   ├── check_preprocessing.py
    │   ├── check_split.py
    │   └── check_dataset.py
    ├── training/
    │   └── train_model.py            # Training loop + TensorBoard + ONNX export
    └── evaluation/
        └── evaluate.py               # Metrics, confusion matrix, misclassification
```

---

## 5) Dataset Collection

The **ArASL Database 54K Final** dataset is downloaded from Kaggle.

- **54,049 images** of Arabic Sign Language hand gestures
- **32 letter classes** covering the Arabic alphabet
- Real handwritten signs photographed under varying conditions
- Stored inside: `dataset/raw/archive/ArASL_Database_54K_Final/`

---

## 6) Dataset Inspection and Analysis

This stage includes:
- Number of classes (32 Arabic letters)
- Number of images per class
- Image dimensions inspection
- Dataset imbalance analysis
- Corrupted image detection
- Sample visualization per class
- Distribution bar plots (Seaborn/Matplotlib)

**Script:** `src/preprocessing/dataset_analysis.py`

---

## 7) Manual Dataset Splitting

The dataset is manually divided using stratified splitting to maintain class balance:

| Split      | Ratio | Purpose               |
|------------|-------|-----------------------|
| Training   | 70%   | Model learning        |
| Validation | 15%   | Hyperparameter tuning |
| Testing    | 15%   | Final evaluation      |

**Script:** `src/preprocessing/split_dataset.py`

---

## 8) Data Preprocessing

Preprocessing pipeline for inference and evaluation:
- Resize to **224×224** (MobileNetV2 input requirement)
- Convert to Tensor
- Normalize with ImageNet statistics:
  - Mean: `[0.485, 0.456, 0.406]`
  - Std: `[0.229, 0.224, 0.225]`
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) applied at inference
  to bridge domain gap between ArASL training images and live webcam frames

**Script:** `src/preprocessing/transforms.py` → `eval_transform`

---

## 9) Data Augmentation (Training Only)

Advanced augmentation using **Albumentations** to improve generalization:

| Technique        | Parameters                      | Purpose                         |
|------------------|---------------------------------|---------------------------------|
| Rotation         | ±10°, p=0.6                     | Angle variation                 |
| ShiftScaleRotate | shift=5%, scale=5%, p=0.5       | Position/size variation         |
| ColorJitter      | brightness=0.2, contrast=0.2, p=0.5 | Lighting variation          |
| GaussNoise       | var=(5, 25), p=0.3              | Camera noise simulation         |
| MotionBlur       | kernel=3, p=0.2                 | Hand movement blur simulation   |

> **Note:** HorizontalFlip is intentionally excluded — mirroring a hand changes
> the letter identity in Arabic Sign Language.

**Script:** `src/preprocessing/transforms.py` → `train_transform`

---

## 10) DataLoader Preparation

PyTorch `ImageFolder` and `DataLoader` are used for efficient batch loading.

| Setting     | Value                            |
|-------------|----------------------------------|
| Batch Size  | 32                               |
| Num Workers | 0 (Windows safe default)         |
| Shuffle     | True (train only)                |

**Script:** `src/dataloader.py`

---

## 11) Configuration File

`config.py` is the **single source of truth** for all settings. Every script
imports from it — no hardcoded values anywhere else.

Key settings stored:
- Paths (dataset, models, outputs)
- Image size, channels, normalization stats
- Batch size, learning rate, epochs, weight decay
- Label smoothing, confidence thresholds
- Device selection (CUDA / CPU)
- Random seed for reproducibility

---

## 12) Transfer Learning Model — MobileNetV2

Instead of training a CNN from scratch, **MobileNetV2** pre-trained on ImageNet
is fine-tuned for Arabic Sign Language recognition.

**Architecture:**
```
MobileNetV2 (ImageNet pretrained backbone)
    └── Custom Classifier Head:
        ├── Dropout(p=0.3)
        └── Linear(1280 → 32 classes)
```

**Why MobileNetV2:**
- Lightweight and fast — suitable for real-time webcam inference
- Strong feature extraction from ImageNet pre-training
- Achieves high accuracy with limited training data

**Script:** `src/model.py`

---

## 13) Training Phase

Training is performed on **Kaggle GPU** using the following settings:

| Setting          | Value                          |
|------------------|--------------------------------|
| Loss Function    | CrossEntropyLoss (label_smoothing=0.05) |
| Optimizer        | Adam                           |
| Learning Rate    | 0.001                          |
| Weight Decay     | 1e-4                           |
| Epochs           | 15                             |
| LR Scheduler     | ReduceLROnPlateau (patience=2) |

**Training monitoring with TensorBoard:**
- Loss/train and Loss/val per epoch
- Acc/train and Acc/val per epoch
- Logs saved to: `outputs/tensorboard_logs/`

```bash
tensorboard --logdir outputs/tensorboard_logs
```

**Script:** `src/training/train_model.py`

---

## 14) Model Saving and ONNX Export

Two artifacts are saved after training:

| File                     | Purpose                                |
|--------------------------|----------------------------------------|
| `models/best_model.pth`  | Best checkpoint (by validation accuracy) |
| `models/best_model.onnx` | Exported for 2–3× faster CPU inference |

The ONNX export happens automatically at the end of training using the best
checkpoint, with dynamic batch axis support.

---

## 15) Validation and Testing

Full evaluation on the held-out test set using:

| Metric           | Tool                    |
|------------------|-------------------------|
| Accuracy         | scikit-learn            |
| Precision        | scikit-learn (weighted) |
| Recall           | scikit-learn (weighted) |
| F1-Score         | scikit-learn (weighted) |
| Confusion Matrix | scikit-learn + Seaborn  |

**Script:** `src/evaluation/evaluate.py`

---

## 16) Misclassification Analysis

The evaluation script identifies and analyzes:
- Frequently confused Arabic letter pairs
- Similar hand gesture patterns (e.g., ب vs ت vs ث)
- Difficult samples with low confidence scores
- Per-class accuracy breakdown
- Worst-performing classes

---

## 17) Visualization

| Visualization           | Tool                   | Script                          |
|-------------------------|------------------------|---------------------------------|
| Training curves         | TensorBoard            | Auto-generated during training  |
| Confusion matrix        | Seaborn heatmap        | `src/evaluation/evaluate.py`    |
| Augmentation samples    | Matplotlib             | `src/preprocessing/visualize_augmentation.py` |
| Dataset distribution    | Seaborn bar plot       | `src/preprocessing/dataset_analysis.py` |
| Misclassified samples   | Matplotlib grid        | `src/evaluation/evaluate.py`    |

---

## 18) Real-Time Streamlit WebRTC Application

The final demo is a fully interactive application with:

**Features:**
1. Live webcam feed via WebRTC (browser-based, no setup)
2. Real-time hand detection using MediaPipe Hand Landmarker
3. Hand ROI cropping + background blur
4. Arabic letter recognition with confidence score
5. Top-3 predictions display
6. **Gamified learning system:**
   - Points per correct letter
   - Streak bonus system
   - Words to spell (Easy: 3-letter / Hard: 4+ letters)
   - Timer per word
   - Statistics sidebar (accuracy, best streak, best time)
7. Auto-advance mode (hands-free progression)
8. Manual verify + skip buttons
9. Arabic UI (RTL layout)

**Script:** `app.py`

```bash
streamlit run app.py
```

---

## 19) Experiment Tracking

All experiments are tracked via TensorBoard:
- Different learning rates
- Batch size comparison
- With vs. without augmentation
- With vs. without label smoothing
- Per-epoch validation accuracy

---

## 20) Final Demo Flow

```
User opens browser → Streamlit app loads
    → Selects difficulty (Easy/Hard)
    → Word appears in Arabic script
    → Clicks START on webcam
    → Shows each letter to sign
    → MediaPipe detects hand
    → MobileNetV2 classifies sign
    → System validates and advances automatically
    → Score + streak updated in real-time
    → Word completed → balloons animation
    → New word selected
```

---

## 21) Final Academic Report

The final report is written using **Overleaf + LaTeX** and includes:

- Abstract
- Introduction & Motivation
- Related Work
- Dataset Description
- Methodology (model, augmentation, training)
- Results & Metrics
- Confusion Matrix & Misclassification Analysis
- Application Demo
- Discussion & Limitations
- Conclusion
- References

---

## 22) Achieved Performance

| Metric         | Value      |
|----------------|------------|
| Test Accuracy  | **99.53%** |
| Model          | MobileNetV2 (fine-tuned) |
| Dataset        | ArASL 54K (32 classes)   |
| Training Time  | ~15 epochs on Kaggle GPU |
| Inference      | Real-time (webcam 30 FPS)|

---

*ArSignTutor | Arabic Sign Language Recognition | MobileNetV2 + MediaPipe + Streamlit*
