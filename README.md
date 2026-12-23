# Skin Cancer Classification

**A deep-learning-based skin-lesion image classification project using ResNet-50.**

Skin Cancer Classification is a Flask application developed to explore the use of transfer learning for binary skin-lesion image classification.

It uses a ResNet-50 model built with TensorFlow and Keras to classify uploaded dermoscopic images into benign and malignant categories. The application also provides image-processing visualisations and optional Telegram notifications.



## Features

- User registration and login.
- Upload skin-lesion images for classification.
- Binary classification into benign and malignant categories.
- Display prediction confidence.
- Image preprocessing using OpenCV.
- Visualise grayscale, edge detection, thresholding and sharpening outputs.
- Show general treatment information for the predicted class, as in the original project. It is example text, not advice for a patient.
- Display model training accuracy and loss graphs.
- Optional Telegram notifications for prediction results.

## Screenshots

### Choose an image

![Image selection page](Screenshots/Screenshot%202026-12-22%20083318.png)

![Picking a dermoscopic image from a folder](Screenshots/Screenshot%202026-12-22%20083507.png)

### Result with the image-processing views

![Result page with grey, edge, threshold and sharpened views](Screenshots/Screenshot%202026-12-22%20084207.png)



### Training graphs

![Accuracy per epoch](Screenshots/Screenshot%202026-12-22%20084234.png)

![Loss per epoch](Screenshots/Screenshot%202026-12-22%20084252.png)

## Architecture

```text
                  Web Browser
                      |
                      v
                Flask Application
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
    Authentication  Image       Prediction
                    Upload
                      |
                      v
               OpenCV Processing
                      |
                      v
               ResNet-50 Model
              (TensorFlow / Keras)
                      |
                      v
              Classification Result
                Benign / Malignant
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Result Display          Telegram API
          |
          v
       SQLite
```

### Technology Stack

| Component | Technologies |
|---|---|
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript, Jinja |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | ResNet-50 |
| Image Processing | OpenCV, NumPy |
| Evaluation | scikit-learn |
| Database | SQLite |
| Notifications | Telegram Bot API |

## Model Evaluation

These results come from `models/metrics.json`, measured on 1,000 held-out images.

| Metric | Reported Result |
|---|---:|
| Accuracy | 87.8% |
| ROC-AUC | 0.948 |
| Sensitivity (Malignant Recall) | 88.6% |
| Specificity (Benign Recall) | 87.0% |

### Reported Confusion Matrix

| Actual / Predicted | Benign | Malignant |
|---|---:|---:|
| Benign | 435 | 65 |
| Malignant | 57 | 443 |

These metrics describe the documented evaluation dataset. They do not establish performance on real-world clinical populations or prove that the application is suitable for medical diagnosis.

## Getting Started

### Prerequisites

- Python 3.10 to 3.12
- pip
- The trained model weights

### Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd DermaScan
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Model Setup

The trained model file is intentionally not included in the repository.

Place the compatible model file in the `models/` directory:

```text
models/
    ResNet50_model.h5
```

The app starts without it, but shows a message instead of a prediction. See `models/README.md`.

### Settings

```bash
cp .env.example .env
```

Set `FLASK_SECRET_KEY` to a long random string. Without it the app still runs, but everyone is signed out on each restart.

### Run the Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Create an account, sign in and choose a JPG or PNG image (up to 10 MB).

`python app.py` uses Flask's development server. To let others use the app, run it with Waitress behind HTTPS and set `SESSION_COOKIE_SECURE=1`:

```bash
waitress-serve --port=5000 app:app
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a stand-in for the model, so TensorFlow and the weights are not needed. GitHub Actions runs them on every push to `main` and every pull request.

## Retraining the Model

The project uses a melanoma skin cancer image dataset for training.

The dataset should follow this structure:

```text
data/
    train/
        benign/
        malignant/

    val/
        benign/
        malignant/
```

Run the training script:

```bash
python train.py --train-dir data/train --val-dir data/val --epochs 10 --fine-tune-epochs 5
```

The dataset must be obtained separately. Check its original source and licence before use.

## Telegram Integration

Skin Cancer Classification supports optional Telegram notifications through the Telegram Bot API.

To configure it:

1. Create a bot using Telegram's `@BotFather`.
2. Put the bot token in `TELEGRAM_BOT_TOKEN` in `.env`.
3. Open the bot in Telegram and press Start.

Every result is sent to everyone who has pressed Start on the bot. To limit that, list the chat IDs in `TELEGRAM_CHAT_IDS`.

Never commit actual Telegram tokens or credentials.



> **About the workflows under `.github/workflows/`:** they run on GitHub for the repository maintainer. If you cloned this repo for your own use, you can ignore them.

## Limitations

- The model performs only binary benign/malignant classification.
- It does not identify specific skin cancer subtypes.
- The model was developed using dermoscopic images, so ordinary phone photographs may not be suitable inputs.
- Dataset limitations and differences in imaging conditions can affect predictions.
- The reported evaluation metrics are not evidence of clinical validation.
- Model weights and training data are not included in the repository and must be supplied separately.

## Project Structure

```text
app.py
    Flask application entry point

models/
    Trained model weights (not included)

templates/
    HTML templates

static/
    CSS, JavaScript and training graphs

classifier.py
    Loads the model and predicts

train.py
    Model training pipeline

RESNET_50_TRAIN.py
    The original 2024 training script, kept for reference. It needs an older TensorFlow.

tests/
    Automated tests

requirements.txt
    Python dependencies

user_data.db
    SQLite user accounts, created on first start (not committed)
```

Developed on Dec 2024 and hosted on  github on dec 2026.