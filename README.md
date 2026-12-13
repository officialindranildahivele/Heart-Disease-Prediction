# Heart Disease Prediction

A Flask web application that uses a TensorFlow/Keras artificial neural network to estimate heart-disease risk from 13 clinical inputs. It includes a dashboard, prediction history, PDF-assisted form filling, and downloadable PDF reports.

> **Medical disclaimer:** This project is for educational purposes only. Its output is not a diagnosis and must not be used to make healthcare decisions. Consult a qualified healthcare professional for medical advice.

## Features

- Register and sign in to a local account.
- Enter clinical values and receive a `Risk` or `Safe` model result.
- View a dashboard and a history of saved predictions.
- Upload a PDF to extract values for the prediction form.
- Download a PDF report for a saved prediction.
- Run inference using the included trained model and feature scaler.

## Tech stack

- Python and Flask
- TensorFlow/Keras
- NumPy, pandas, scikit-learn
- SQLite
- pdfplumber and ReportLab

## Getting started

### Requirements

- Python installed with a version supported by the TensorFlow release available for your operating system.
- pip

### Install

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/officialindranildahivele/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies and start the app from the repository root:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
export FLASK_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser. The app creates `patients.db` and its tables on startup. The trained model and scaler are stored in `models/`. Set a stable, private `FLASK_SECRET_KEY` in your deployment environment; do not commit it.

## Model and input data

The app expects 13 values, in this order:

`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`

Use the form’s labels and choices when entering encoded categorical values. The model applies the included `StandardScaler` before prediction. The app reads its classification threshold from `models/prediction_threshold.txt`; the displayed confidence is a model score, not a clinically validated probability.

The training script reads:

```text
dataset/Dataset--Heart-Disease-Prediction-using-ANN (1).csv
```

To retrain the model from the repository root:

```bash
python train_model.py
```

This writes updated model artifacts under `models/`. Retraining is optional; the committed model, scaler, and threshold are used for normal app startup.
The training script selects its classification threshold using a validation split, saves it alongside the model, and reports final metrics on a separate, untouched test split.

Latest deterministic retraining (seed 8; 303 rows; 61 held-out test rows) achieved **83.61% test accuracy** at the validation-selected threshold of **0.48** (88.52% validation accuracy). This is a result from one dataset split, not a clinically validated performance claim.

## Tests

Install Flask and pytest, then run the test suite:

```bash
python -m pip install Flask pytest
python -m pytest -q
```

GitHub Actions runs this test suite on pushes and pull requests.

## Project structure

```text
.
├── app.py              # Flask routes and prediction/report logic
├── database.py         # SQLite initialization and schema updates
├── dataset/            # Training data
├── models/             # Trained model, fitted scaler, and prediction threshold
├── templates/          # Flask HTML templates
├── train_model.py      # Model training script
└── requirements.txt    # Python dependencies
```

## Security and deployment

This repository is an educational prototype, not a production-ready medical service. It requires `FLASK_SECRET_KEY` from the environment, stores passwords as salted Werkzeug hashes, and hashes existing plaintext passwords during database startup migration. Before deploying or handling real or sensitive data:

- Configure HTTPS, secure cookie settings, input validation, and a production server.
- Review consent, privacy, retention, and access controls for uploaded PDFs and stored health information.
- Flask debug mode is off by default; do not enable it in production.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
