# Dataset Directory (`data_set/`)

Large binary IDX dataset files (~170 MB total) are excluded from Git via `.gitignore`.
To train models from scratch, download the **EMNIST** (and/or **MNIST**) IDX files and extract them into this folder:

### EMNIST Letters (`A–Z`, 26 classes)
- `emnist-letters-train-images-idx3-ubyte`
- `emnist-letters-train-labels-idx1-ubyte`
- `emnist-letters-test-images-idx3-ubyte`
- `emnist-letters-test-labels-idx1-ubyte`

### MNIST / EMNIST Digits (`0–9`, 10 classes)
- `emnist-mnist-train-images-idx3-ubyte` (or `train-images-idx3-ubyte`)
- `emnist-mnist-train-labels-idx1-ubyte` (or `train-labels-idx1-ubyte`)
- `emnist-mnist-test-images-idx3-ubyte` (or `t10k-images-idx3-ubyte`)
- `emnist-mnist-test-labels-idx1-ubyte` (or `t10k-labels-idx1-ubyte`)

> **Tip:** You do **not** need the dataset files just to draw and test recognition—the repository already includes pretrained models in `models/harf_model.bin` and `models/rakam_model.bin`. If you click **Load Dataset** without IDX files present, the app also provides a built-in synthetic dataset generator for quick testing.
