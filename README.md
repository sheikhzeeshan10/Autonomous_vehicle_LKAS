# Autonomous Vehicle Lane-Keep Assist (LKAS)

An autonomous-vehicle prototype that combines classical computer vision with a TensorFlow/Keras CNN to detect road lanes and predict steering angles from camera images.

![ML presentation](ML.pptx)

> **Privacy notice:** The project uses a private, locally collected dataset. The dataset is not included because it is not publicly distributable.

## Overview

This project implements two connected lane-assistance approaches:

1. **Classical lane detection** — HSV masking, Canny edge detection, region masking, Hough line detection, and steering-angle estimation with OpenCV.
2. **Deep-learning steering prediction** — a CNN trained to map road images directly to a steering angle.

The CNN pipeline follows the NVIDIA-style regression approach: preprocess each image, apply random augmentation during training, and predict a continuous steering angle.

## Results

| Metric | Result |
|---|---:|
| Test MSE | 5.0 |
| Test R² | 92.59% |
| Test samples | 100 |

The model was evaluated on a held-out sample from the private project dataset. The dataset and exact image ordering are not included in this repository.

## System pipeline

```text
Road image
    |
    +-- OpenCV lane detection
    |       |
    |       +-- HSV masking
    |       +-- Canny edge detection
    |       +-- Region masking
    |       +-- Hough line detection
    |       +-- Lane-line averaging
    |       +-- Steering-angle calculation
    |
    +-- CNN steering prediction
            |
            +-- Crop lower image region
            +-- Convert RGB to YUV
            +-- Gaussian blur
            +-- Resize to 200 x 66
            +-- Normalize pixels
            +-- CNN regression
            +-- Steering angle
```

## Repository structure

```text
.
├── notebooks/
│   ├── 01_lane_detection.ipynb
│   └── 02_steering_angle_model.ipynb
├── models/
│   ├── Z_LKAS_chk.h5
│   └── Z_LKAS_final.h5
├── ML.pptx
├── requirements.txt
└── README.md
```

The original notebook files remain available at the repository root for traceability. The names under `notebooks/` provide a descriptive entry point to the project.

## Dataset

The dataset is **private** and was collected during the project. It is not redistributed or publicly downloadable.

Each image filename contains the corresponding steering-angle value using the project's format:

```text
image_name_090.png
              ^
              └── steering angle
```

The project assumes:

- Steering angle `90` represents straight ahead
- Angles below `90` represent left steering
- Angles above `90` represent right steering
- Images are PNG files

To use this code with a private dataset:

```text
data/
└── images/
    ├── frame_090.png
    ├── frame_091.png
    └── ...
```

Set `data_dir` in the notebook to the local `data/images` directory. Keep the private dataset outside version control.

## Model architecture

The TensorFlow/Keras CNN uses five convolutional layers and three dense layers:

- Input: `66 x 200 x 3`
- Convolution filters: `24, 36, 48, 64, 64`
- Activation: ELU
- Dense layers: `100, 50, 10`
- Output: one continuous steering angle
- Loss: mean squared error
- Optimizer: Adam with learning rate `1e-3`

## Data augmentation

The training pipeline randomly applies:

- Horizontal/vertical panning
- Zoom
- Blur
- Brightness adjustment
- Horizontal flipping
- Steering-angle correction after flipping

## Setup

Recommended environment:

- Python 3.10
- TensorFlow/Keras
- OpenCV
- NumPy
- pandas
- scikit-learn
- imgaug
- Pillow
- Matplotlib

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Launch the notebooks:

```bash
jupyter notebook
```

Open the notebooks from the `notebooks/` directory.

## Usage

### 1. Classical lane detection

The lane-detection notebook:

1. Loads a road image
2. Converts it to HSV
3. Selects the blue lane region
4. Detects edges
5. Masks the lower road region
6. Applies probabilistic Hough lines
7. Separates left and right lane candidates
8. Calculates the vehicle's steering angle

Missing lane detections should be handled gracefully rather than assuming both lanes are always visible.

### 2. CNN steering prediction

The steering-prediction notebook:

1. Loads private local training images
2. Extracts steering angles from filenames
3. Applies preprocessing and augmentation
4. Creates train/validation splits
5. Trains the CNN
6. Saves checkpoint and final model weights
7. Evaluates predictions

The included model files are:

- `Z_LKAS_final.h5` — final saved model
- `Z_LKAS_chk.h5` — best checkpoint

Model loading example:

```python
from tensorflow.keras.models import load_model

model = load_model("models/Z_LKAS_final.h5")
predicted_angle = model.predict(preprocessed_image)
```

## Limitations

- The training dataset is private and cannot be redistributed.
- Consecutive driving frames may be correlated, so evaluation should use driving runs or sequences as groups where possible.
- The Hough lane approach depends on lane and lighting conditions.
- The CNN is sensitive to camera position and road appearance.
- This is a research prototype, not a vehicle-control system.
- HDF5 model files may require matching TensorFlow/Keras versions.

## Future improvements

- Add a public demo video or representative non-sensitive images
- Build a modular Python inference script
- Add unit tests for preprocessing and lane-line fallback behavior
- Use scene-level train/validation/test splits
- Compare against a simple baseline model
- Report additional metrics such as MAE and angle error distributions
- Improve robustness to missing or partially visible lanes
- Export a portable ONNX or TensorFlow Lite model
- Add a data collection and calibration document

## Technologies

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- pandas
- scikit-learn
- imgaug
- Matplotlib
- Jupyter Notebook

## Presentation

A project presentation is available here: [ML.pptx](ML.pptx)

## Author

**Sheikh Zeeshan**

- GitHub: https://github.com/sheikhzeeshan10
