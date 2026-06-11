# Neural Network from Scratch

A clean, from-scratch implementation of a deep neural network library in Python and NumPy. This project is heavily inspired by and builds upon the concepts taught in the excellent book/course [Neural Networks from Scratch (nnfs.io)](https://nnfs.io/) by Harrison Kinsley & Daniel Kukieła.

This repository demonstrates the core mechanics behind deep learning without relying on major frameworks like TensorFlow or PyTorch. It features a fully functional training pipeline, backpropagation, modern optimizers, and extensive visualization tools to see the network learning in real-time.

![Neural Network Training Flow](assets/network_training.gif)

## Features

- **Custom Neural Network Engine (`nn/`)**: Contains implementations for `Model`, `Layers` (Dense, Dropout), `Activations` (ReLU, Softmax), `Losses` (Categorical Crossentropy), `Optimizers` (Adam), and `Metrics`.
- **Visualization Tools (`utils/`)**: Robust visualization scripts leveraging Matplotlib and Manim to dynamically plot:
  - Loss and Accuracy over epochs.
  - The Gradient Descent Landscape (using PCA on the weights).
  - The Backpropagation flow of gradients through the network's neurons.
- **Training Pipeline (`train.py`)**: A ready-to-run training script on the Fashion MNIST dataset.
- **Inference (`predict.py`)**: A script to perform predictions on new images, illustrating the complete end-to-end flow.

## Requirements

The project relies entirely on basic numerical computing and visualization libraries:

- Python 3.9+
- `numpy`
- `opencv-python` (for image loading/saving)
- `matplotlib` (for graphing)
- `scikit-learn` and `scipy` (for PCA and landscape visualization)
- `manim` (for summary animations)
- `nnfs` (for dataset fetching and deterministic seeding)

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/neural-network-from-scratch.git
   cd neural-network-from-scratch
   ```

2. **Create a virtual environment and activate it**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows, use `.venv\Scripts\activate`
   ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the Model

Run the main training script. It will fetch the Fashion MNIST dataset, train the network, and automatically generate training visualization videos/images in the `results/` folder.

```bash
# Train a small network (fastest, default)
python train.py --size small

# Train a larger network with more epochs
python train.py --size normal
```

This will:
- Train the model.
- Save the trained weights to the `models/` directory.
- Generate a dynamic GIF showing the backpropagation flow and the loss landscape.

![Training Metrics](assets/training_metrics.png)
![Loss Landscape](assets/loss_landscape.gif)

### 2. Running Inference

To test the trained model on an image, use the `predict.py` script. *Note: Ensure you have an image in the `samples/` directory and a trained model in `models/` before running this.*

```bash
python predict.py
```

It will output the predicted class and display an interactive visualization showing the active neurons in the network!

![Inference Visualization](assets/inference_visualization.png)

## Project Structure

```
.
├── nn/                 # The core neural network engine (layers, optimizers, etc.)
├── scripts/            # Helper scripts (dataset extraction, manim summaries)
├── utils/              # Tools for plotting and visualizing the network
├── train.py            # Main training pipeline
├── predict.py          # Inference script (loads model and visualizes prediction)
├── requirements.txt    # Python dependencies
└── .gitignore          # Git ignore rules for datasets, models, and results
```

*(Note: Data, compiled models, and result outputs are excluded from this repository by default to keep it lightweight.)*

## Credits

Special thanks to the [Neural Networks from Scratch](https://nnfs.io/) project for providing the foundational theory and structure that made this implementation possible.
