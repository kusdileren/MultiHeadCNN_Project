<div align="center">

# 🧠 Multi-Head CNN — MNIST Digits & EMNIST Letters Recognizer

**Pure C++17 / C++/CLI (WinForms) 2-Layer Multi-Head Convolutional Neural Network built from scratch — zero external ML or vision libraries.**

🇬🇧 **English** | [🇹🇷 Türkçe](README.tr.md)

[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=flat-square)](build.bat)
[![Language](https://img.shields.io/badge/Language-C%2B%2B17%20%2F%20C%2B%2B%2FCLI-00599C?style=flat-square)](src/Network.h)
[![Framework](https://img.shields.io/badge/.NET%20Framework-4.8%20WinForms-512BD4?style=flat-square)](src/Form1.h)
[![License](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](LICENSE)

</div>

---

## 📌 Overview

This desktop application implements a **2-Layer Multi-Head CNN** completely from scratch in pure C++ (`std::vector`) with an interactive **WinForms (`PictureBox`)** dark dashboard UI. It recognizes handwritten **digits (`0–9`, 10 classes)** and **uppercase letters (`A–Z`, 26 classes)** drawn with the mouse, trains on official binary IDX datasets, plots real-time **Train & Validation loss curves**, and visualizes internal **Conv2D & MaxPooling feature maps** layer by layer.

### ✨ Key Features
- **From-Scratch Deep Learning Engine (`src/Network.h`):** Forward pass, full backpropagation (Conv2D, MaxPool2x2 argmax routing, Flatten, Dense, Softmax + Cross-Entropy), He/Xavier initialization, Mini-Batch SGD (`B = 32`), and gradient clipping (`[-5, +5]`)—no PyTorch, TensorFlow, or OpenCV.
- **2-Layer Shared CNN + Multi-Head Classifier:** Shared `Conv1 → Pool1 → Conv2 → Pool2 → Flatten → Dense` feature extractor feeding two independent Softmax heads (10-class Digit Head and 26-class Letter Head).
- **Stratified Validation & Best-Model Checkpointing:** Splits loaded training data into **90% Train / 10% Validation** per class without touching the official test set. Tracks validation loss and accuracy at every epoch, restores the best validation checkpoint (`WeightSnapshot`), and evaluates the untouched test set on a background thread (zero UI freeze).
- **Custom Binary IDX Reader (`src/DatasetReader.h`):** Reads native MNIST/EMNIST `idx3-ubyte` / `idx1-ubyte` files with automatic EMNIST orientation transpose, exact per-class sample quotas, and a synthetic fallback generator.
- **Interactive Canvas & Feature Map Explorer (`src/Form1.h`, `src/FeatureMapForm.h`, `src/Process.cpp`):** Area-averaging downscale to `28×28`, class confidence histogram, live Train/Validation loss plot, circular accuracy gauge, and a 2-tab Feature Map Inspector (`Conv1/Pool1` & `Conv2/Pool2`).
- **Pretrained Models Included (`models/`):** Versioned binary model format (`v3`, backward-compatible with `v1`/`v2`) storing weights, architecture, test accuracy, best validation epoch, and both Train/Validation loss histories. Models auto-load on startup and mode switch.

---

## 🏗️ Network Architecture

```mermaid
flowchart LR
    IN["Input<br/>28×28×1"] --> C1["Conv2D_1 (3×3, pad=1)<br/>+ LeakyReLU (α=0.01)<br/>28×28×F1"]
    C1 --> P1["MaxPool_1 (2×2, s=2)<br/>14×14×F1"]
    P1 --> C2["Conv2D_2 (3×3, pad=1)<br/>+ LeakyReLU (α=0.01)<br/>14×14×F2"]
    C2 --> P2["MaxPool_2 (2×2, s=2)<br/>7×7×F2"]
    P2 --> FL["Flatten<br/>49 × F2"]
    FL --> DN["Shared Dense (FCN)<br/>+ LeakyReLU<br/>128 Neurons"]
    DN --> DH["Digit Head (Softmax)<br/>10 Classes (0–9)"]
    DN --> LH["Letter Head (Softmax)<br/>26 Classes (A–Z)"]
```

### Default Configuration (`F1 = 16`, `F2 = 32`, `Dense = 128`)

| Layer | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | ---: |
| `Conv2D_1` (`3×3`, pad=1, LeakyReLU) | `28 × 28 × 1` | `28 × 28 × 16` | `160` |
| `MaxPool_1` (`2×2`, stride=2) | `28 × 28 × 16` | `14 × 14 × 16` | `0` |
| `Conv2D_2` (`3×3`, pad=1, LeakyReLU) | `14 × 14 × 16` | `14 × 14 × 32` | `4,640` |
| `MaxPool_2` (`2×2`, stride=2) | `14 × 14 × 32` | `7 × 7 × 32` | `0` |
| `Flatten` → `Shared Dense` (LeakyReLU) | `1,568` | `128` | `200,832` |
| `Digit Head` (Softmax) | `128` | `10` | `1,290` |
| `Letter Head` (Softmax) | `128` | `26` | `3,354` |
| **Total** | — | — | **`210,276` (~841 KB)** |

### Pretrained Model Results (`models/`)

| Model File | Task | Architecture | Epochs | Best Validation Acc | Untouched Test Acc |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `models/rakam_model.bin` | MNIST Digits (`0–9`) | `16 → 32`, Dense `128` | 12 | `98.67%` (Ep 11) | **`98.91%`** |
| `models/harf_model.bin` | EMNIST Letters (`A–Z`) | `16 → 32`, Dense `128` | 15 | `91.67%` (Ep 11) | **`91.32%`** |

---

## 📂 Project Structure

```text
MultiHeadCNN_Project/
├── src/
│   ├── Main.cpp             # WinForms [STAThread] application entry point
│   ├── Form1.h              # Dark dashboard UI, drawing canvas, worker thread, live graphs
│   ├── FeatureMapForm.h     # 2-layer Conv2D & MaxPooling feature map visualizer
│   ├── Network.h            # Pure C++ Multi-Head CNN (Forward, Mini-Batch SGD Backprop, v3 Save/Load)
│   ├── DatasetReader.h      # Binary MNIST/EMNIST IDX reader (auto-transpose & per-class quotas)
│   ├── Process.h            # Canvas preprocessing & bitmap helper declarations
│   ├── Process.cpp          # Area-averaging 28×28 canvas normalization
│   └── pch.h                # Common standard & Windows headers
├── models/
│   ├── harf_model.bin       # Pretrained EMNIST Letters model (91.32% test accuracy)
│   └── rakam_model.bin      # Pretrained MNIST Digits model (98.91% test accuracy)
├── data_set/
│   └── README.md            # Instructions for placing local IDX dataset files
├── build.bat                # One-click MSVC x64 release build script
├── .gitignore
├── LICENSE
├── README.md                # English documentation
└── README.tr.md             # Turkish documentation
```

---

## 🛠️ Prerequisites & Build Instructions

### Requirements
- **OS:** Windows 10 / 11 (x64)
- **Compiler:** Visual Studio 2022 (or 2019) with:
  - *Desktop development with C++*
  - *C++/CLI support for v143 build tools*
  - *.NET Framework 4.8 targeting pack*

### Build & Run
1. Clone the repository:
   ```bash
   git clone https://github.com/kusdileren/MultiHeadCNN_Project.git
   cd MultiHeadCNN_Project
   ```
2. Run the build script (automatically locates Visual Studio via `vswhere.exe`):
   ```cmd
   build.bat
   ```
3. Launch the compiled executable:
   ```cmd
   MultiHeadCNN_App.exe
   ```

> **Manual MSVC command (from `x64 Native Tools Command Prompt for VS 2022`):**
> ```cmd
> mkdir build
> cl.exe /O2 /clr /EHa /MD /std:c++17 /utf-8 /Isrc src\Process.cpp src\Main.cpp /Fo:build\ /Fe:MultiHeadCNN_App.exe /link /ENTRY:main /SUBSYSTEM:WINDOWS
> ```

---

## 🚀 Usage Guide

### 1. Instant Recognition (Pretrained Models)
- On startup, `models/harf_model.bin` (Letters) loads automatically. Switch the mode dropdown to **MNIST Rakam** to auto-load `models/rakam_model.bin` (Digits).
- Draw a letter or digit on the white canvas using the mouse and click **Tanı (Predict)**.
- Click **Öznitelik Haritaları (Feature Maps)** to inspect the normalized activation outputs of `Conv1 (28×28)`, `Pool1 (14×14)`, `Conv2 (14×14)`, and `Pool2 (7×7)`.
- Click **Histogramı Göster** to view the Softmax confidence distribution across all classes.

### 2. Training from Scratch
1. Download the official **EMNIST** binary IDX dataset (see [data_set/README.md](data_set/README.md)) and place the files into `data_set/`.
2. Select the target mode (**EMNIST Harf** or **MNIST Rakam**), choose samples per class (`Train` and `Test`), and click **Veri Setini Yükle (Load Dataset)**.
3. Configure filter depth (`8→16`, `16→32`, `32→32`), Dense neurons (`64`, `128`, `256`), epochs, and learning rate (`eta`, default `0.0500`), then click **Eğitimi Başlat (Start Training)**.
4. Watch both **Train Loss** (red) and **Validation Loss** (cyan) update live. When training finishes, the best validation checkpoint is restored, evaluated on the untouched test set in the background, and automatically saved to `models/`.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
