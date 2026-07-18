# Facial Expression Recognition

A Google Colab project that classifies facial expressions from normalized facial-landmark features. The notebook extracts four features from dlib's 68-point landmark detector and trains a TensorFlow dense neural network on CK+ images.

## Features

- CK+ image loading by emotion category
- 68-point facial landmark detection with dlib
- Normalized mouth and eyebrow feature extraction
- TensorFlow neural-network training and held-out evaluation
- Model saving to Google Drive
- Colab webcam inference with on-image prediction annotations

## Technologies used

- Python
- Google Colab and Google Drive
- TensorFlow / Keras
- dlib
- OpenCV
- NumPy
- scikit-learn

## Dataset information

This project expects the CK+ dataset organized as `CK+48/<emotion>/<image files>`, with the emotion directories `anger`, `contempt`, `disgust`, `fear`, `happy`, `sadness`, and `surprise`.

The CK+ dataset is not included in this repository because it is subject to licensing terms. Download it separately, comply with its license, and place it in your configured data directory. The dlib `shape_predictor_68_face_landmarks.dat` file is also not included and must be downloaded separately.

## Setup instructions

### 1. Clone the repository

```bash
git clone https://github.com/AkshathK05/facial-expression-recognition.git
cd facial-expression-recognition
```

In Google Colab, the equivalent command is:

```python
!git clone https://github.com/AkshathK05/facial-expression-recognition.git
%cd facial-expression-recognition
```

### 2. Install Python dependencies

For a local Python environment, install the dependencies with:

```bash
pip install -r requirements.txt
```

The notebook installs these packages itself when run in a fresh Colab runtime.

### 3. Request and prepare CK+

CK+ cannot be downloaded with an automated command: it requires an approved, non-commercial research request. Use the [official CK+ resource page](https://www.jeffcohn.net/resources/) and complete the [CK/CK+ database user agreement](https://www.jeffcohn.net/wp-content/uploads/2020/04/CK-AgreementForm.pdf). Do not upload or redistribute the downloaded dataset in this repository.

After your request is approved, place the images in Google Drive in the structure expected by this notebook:

```text
MyDrive/ColabNotebooks/datasets/
└── CK+48/
    ├── anger/
    ├── contempt/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── sadness/
    └── surprise/
```

The official download may need preparation before it matches this seven-folder layout; this repository does not include or redistribute a converted copy.

### 4. Download the landmark predictor

Download dlib's compressed [68-point landmark predictor](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2), extract it, and copy the resulting `.dat` file to the same Google Drive directory:

```bash
wget https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bzip2 -dk shape_predictor_68_face_landmarks.dat.bz2
```

For Colab, save it directly to Drive after mounting Drive:

```python
!wget -q https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
!bzip2 -dk shape_predictor_68_face_landmarks.dat.bz2
!cp shape_predictor_68_face_landmarks.dat /content/drive/MyDrive/ColabNotebooks/datasets/
```

### 5. Run the notebook

Open `Facial_Expression_Recognition.ipynb` in Google Colab, update `PROJECT_DATA_DIR` if your Drive path differs, and run the sections in order.

## How to run

### Train and evaluate in Google Colab

1. Open `Facial_Expression_Recognition.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run **Install Dependencies** and wait for installation to finish.
3. Run **Import Libraries**, then **Mount Google Drive** and authorize Drive access.
4. In **Dataset Setup**, confirm that `PROJECT_DATA_DIR` matches the folder containing `CK+48` and `shape_predictor_68_face_landmarks.dat`.
5. Run **Facial Landmark Feature Extraction**. It should report the number of loaded samples; if it reports zero, check the Drive path and dataset folder layout.
6. Run **Model Training**, followed by **Evaluation**. The notebook prints the actual test accuracy produced by your run.
7. Run **Save Model** to store the trained model at `MODEL_PATH` in Google Drive.

### Run webcam inference

After the model has been saved, run the **Inference** cell and then run this in a new Colab cell:

```python
predict_emotion()
```

Allow camera access when Colab requests it. The notebook captures one image, detects faces, and displays each prediction with its confidence score.

## Future improvements

- Add data validation and a class-distribution report
- Add confusion-matrix and training-history visualizations
- Support robust handling of multiple or missing faces
- Compare the landmark-feature approach with a carefully documented image-based model
- Add reproducible experiment configuration and model versioning
