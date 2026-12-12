# 🧠 Brain Tumor Classification App

A Streamlit web app that classifies brain MRI scans into four categories using three deep learning models side by side, so you can directly compare how a **from-scratch ResNet-18**, an **ImageNet-pretrained ResNet-18**, and a **ResNet-18 with CBAM attention** behave on the same image.

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is **not** a medical device and must not be used for clinical diagnosis.

---

## ✨ Features

- Upload an MRI image (`.jpg`, `.jpeg`, `.png`) and get predictions from **three models at once**
- Side-by-side comparison of architectures in a clean 3-column layout
- Four-class classification: **glioma**, **meningioma**, **pituitary**, and **no tumor**
- Custom **CBAM** (Convolutional Block Attention Module) implementation in PyTorch
- Grad-CAM utility (`utils/gradcam.py`) for visual explanations of predictions
- Training history, curves, and confusion matrices included for every model
- Runs on CPU, so no GPU is needed for inference

---

## 🧪 Models

| Model | Description |
|-------|-------------|
| **ResNet-18 (Scratch)** | Standard ResNet-18 trained from random initialization, with the final FC layer replaced by a 4-class head |
| **ResNet-18 (Pretrained)** | ResNet-18 initialized with ImageNet (`IMAGENET1K_V1`) weights and fine-tuned, with a 4-class head |
| **ResNet-18 + CBAM** | ImageNet-pretrained ResNet-18 backbone with a CBAM block (channel + spatial attention) appended after the last conv stage, followed by global average pooling, dropout (0.5), and a 4-class linear layer |

### CBAM

`layers/cbam.py` implements:

- **Channel Attention**: average- and max-pooled descriptors passed through a shared MLP (reduction ratio 16)
- **Spatial Attention**: channel-wise mean and max maps concatenated and passed through a 7×7 convolution
- **CBAM**: channel attention followed by spatial attention

### Preprocessing

Images are converted to RGB, resized to **224×224**, and normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

---

## 📊 Results

Best validation results over 20 training epochs (from each model's `training_history.csv`):

| Model | Best Val Accuracy | Val F1 |
|-------|:-----------------:|:------:|
| ResNet-18 (Scratch) | 98.32% | 0.982 |
| ResNet-18 (Pretrained) | 99.16% | 0.991 |
| ResNet-18 + CBAM | **99.24%** | **0.992** |

Pretraining gives a clear boost over training from scratch, and adding CBAM attention gives a small further improvement.

Training curves and confusion matrices for each model:

| Model | Training Curve | Confusion Matrix |
|-------|----------------|------------------|
| Scratch | [`training_curve.png`](models/scratch/training_curve.png) | [`confusion_matrix.png`](models/scratch/confusion_matrix.png) |
| Pretrained | [`training_curve.png`](models/pretrained/training_curve.png) | [`confusion_matrix.png`](models/pretrained/confusion_matrix.png) |
| CBAM | [`training_curve.png`](models/cbam/training_curve.png) | [`confusion_matrix.png`](models/cbam/confusion_matrix.png) |

---

## 📁 Project Structure

```
Brain-Tumor-Classification-App/
├── app.py                  # Streamlit app (UI + prediction)
├── requirements.txt        # Python dependencies
├── layers/
│   └── cbam.py             # CBAM attention module
├── utils/
│   ├── model_utils.py      # Model building, weight loading, image preprocessing
│   └── gradcam.py          # Grad-CAM visualization helper
├── models/
│   ├── scratch/            # best_model.pth, training history, curves, confusion matrix
│   ├── pretrained/         # best_model.pth, training history, curves, confusion matrix
│   └── cbam/               # best_model.pth, training history, curves, confusion matrix
├── test_images/            # Sample MRI images, one folder per class
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── assests/                # Additional sample images
└── temp/                   # Uploaded images are saved here at runtime
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 – 3.11 (required by the pinned `torch==2.0.1`)
- `pip`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/prince-kumar-57/Brain-Tumor-Classification-App.git
cd Brain-Tumor-Classification-App

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

---

## 🖱️ Usage

1. Launch the app with `streamlit run app.py`.
2. Click **Upload MRI Image** and choose a `.jpg`, `.jpeg`, or `.png` scan. You can use any image from the `test_images/` folder to try it out.
3. The app shows the uploaded image and the prediction from each of the three models.

---

## 🛠️ Tech Stack

- **PyTorch** and **torchvision**: model definition, pretrained weights, inference
- **Streamlit**: web interface
- **TorchCAM** and **Matplotlib**: Grad-CAM visualizations
- **Pillow**, **NumPy**, **OpenCV**: image handling
- **scikit-learn**: evaluation metrics

---

## 🔮 Future Improvements

- Integrate Grad-CAM heatmaps directly into the Streamlit UI
- Show per-class confidence scores alongside the predicted label
- Add model ensembling / majority voting across the three models
- Deploy to Streamlit Community Cloud or Hugging Face Spaces

---

## 👤 Author

**Prince Kumar**
GitHub: [@prince-kumar-57](https://github.com/prince-kumar-57)

---

## 📄 License

No license has been specified yet. Add a `LICENSE` file to define how others may use this project.
