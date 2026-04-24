# 🌸 Image Classifier with Deep Learning – TensorFlow

**Udacity AI Programming with Python Nanodegree – Final Project**

A deep learning image classifier trained on the [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) dataset using transfer learning with **MobileNet V2** from TensorFlow Hub.

---

## Project Structure

```
udacity-image-classifier/
│
├── Project_Image_Classifier_Project.ipynb  ← Part 1: Development notebook
├── predict.py                              ← Part 2: CLI prediction script
├── utils.py                                ← Shared utility functions
├── label_map.json                          ← Class index → flower name mapping
├── requirements.txt                        ← Python dependencies
│
└── test_images/                            ← Sample images for testing
    ├── cautleya_spicata.jpg
    ├── hard-leaved_pocket_orchid.jpg
    ├── orange_dahlia.jpg
    └── wild_pansy.jpg
```

---

## Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/udacity-image-classifier.git
cd udacity-image-classifier

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Part 1 – Jupyter Notebook

Open and run the notebook to train the classifier:

```bash
jupyter notebook Project_Image_Classifier_Project.ipynb
```

The notebook covers:
1. Loading the Oxford Flowers 102 dataset via `tensorflow_datasets`
2. Building a tf.data pipeline (resize → normalise → batch → prefetch)
3. Transfer learning with MobileNet V2 (frozen backbone + custom head)
4. Training with Early Stopping and ReduceLROnPlateau callbacks
5. Evaluating on the test set
6. Saving the model as `my_model.h5`
7. `process_image` and `predict` functions
8. Sanity-check visualisation

---

## Part 2 – Command Line Application

Use the trained model to classify any flower image from the command line.

### Basic usage

```bash
python predict.py ./test_images/orange_dahlia.jpg my_model.h5
```

### Return top K classes

```bash
python predict.py ./test_images/orange_dahlia.jpg my_model.h5 --top_k 5
```

### Map labels to flower names

```bash
python predict.py ./test_images/orange_dahlia.jpg my_model.h5 \
    --top_k 5 --category_names label_map.json
```

### All arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `image_path` | Path to the input image | required |
| `saved_model` | Path to the saved `.h5` model | required |
| `--top_k` | Return top K predictions | `1` |
| `--category_names` | Path to JSON label map | `None` |

---

## Model Architecture

| Layer | Details |
|-------|---------|
| Input | `(224, 224, 3)` |
| MobileNet V2 | Pre-trained, **frozen** (TF Hub) |
| Dense | 512 units, ReLU |
| Batch Normalisation | — |
| Dropout | rate = 0.4 |
| Dense (output) | 102 units, Softmax |

**Optimizer:** Adam (lr=0.001)  
**Loss:** Sparse Categorical Cross-Entropy  
**Regularisation:** Batch Norm + Dropout + Early Stopping

---

## Dataset

- **Name:** Oxford 102 Flowers
- **Classes:** 102 flower categories
- **Splits:** Train (1020) / Validation (1020) / Test (6149)
- **Loaded via:** `tensorflow_datasets` — no manual download needed

---

## License

This project was completed as part of the Udacity AI Programming with Python Nanodegree. Educational use only.
