# ⚡ NeuroGlow

**NeuroGlow** is a lightweight Python library that turns PyTorch `nn.Sequential` models into high-contrast, dark-tech architecture diagrams using `matplotlib`.

## ✨ Features
- **Zero-config parsing:** Automatically detects `nn.Linear` dimensions, parameter counts, and activation layers (`Tanh`, `ReLU`, `Sigmoid`, etc.).
- **In-node activation glyphs:** Renders mathematical activation curves directly inside hidden neurons.
- **Adaptive synaptic glow:** Automatically scales connection opacity and line thickness based on layer density.
- **Publication-ready export:** Save crisp, high-DPI PNGs or infinite-scale SVGs/PDFs with a single parameter.

## 📦 Installation

Clone the repository and install locally via `pip`:

```bash
git clone [https://github.com/neuroglow-byte/NeuroGlow/tree/main](https://github.com/neuroglow-byte/NeuroGlow/tree/main)
cd neuroglow
pip install .
```

## 🚀 Quick Start

```python
import torch.nn as nn
from neuroglow import plot_sequential

model = nn.Sequential(
    nn.Linear(1, 16),
    nn.Tanh(),
    nn.Linear(16, 16),
    nn.Tanh(),
    nn.Linear(16, 1)
)

# Display and save at 300 DPI
plot_sequential(model, save_path="model_architecture.png")
```

## ⚙️ API Reference

### `plot_sequential(model, save_path=None, show=True, dpi=300, title=...)`

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `nn.Sequential` | *Required* | The PyTorch sequential model to visualize. |
| `save_path` | `Optional[str]` | `None` | Output file path (supports `.png`, `.svg`, `.pdf`). |
| `show` | `bool` | `True` | Opens the interactive `matplotlib` window if `True`. |
| `dpi` | `int` | `300` | Image resolution for raster exports. |
| `title` | `str` | `"NEURAL NETWORK..."` | Custom HUD header title. |

**Returns:** `matplotlib.figure.Figure`

## 📄 License
MIT License
