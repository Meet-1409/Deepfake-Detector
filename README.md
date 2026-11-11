# Real-Lens AI

Real-Lens AI is a local Flask web application for experimenting with image-manipulation detection. It combines RealLens, a custom TensorFlow/Keras classifier (FreqAttentionNet) trained from scratch, with a set of image-forensic checks and a browser-based upload workflow.

This repository is a research and portfolio project, not a forensic verification service. A model prediction is an estimate and should not be treated as proof that an image is authentic or manipulated.

## What Is Implemented

- A Flask server serving a single-page HTML/CSS/JavaScript interface.
- Image uploads for JPG, JPEG, and PNG files, limited to 10 MB per request.
- RGB conversion, resize to `256 x 256`, and normalization to `[0, 1]` before inference.
- FreqAttentionNet (`model/architecture.py`): a residual CNN with channel attention plus a frequency-spectrum branch, loaded from a local `reallens.h5` weights file.
- A training pipeline (`tools/train_reallens.py`) with a train / validation / test split and a tuned decision threshold.
- Binary `Real`/`Edited` classification using the threshold tuned during training (`pretrained/threshold.txt`).
- Forensic checks for signs of photo editing (`model/forensics.py`): editing-software metadata, Error Level Analysis, noise consistency, and cloned regions. These are hints, not proof.
- Optional user feedback stored in a local CSV file for the retraining path.
- A manual `/retrain` endpoint that fine-tunes the in-memory model from valid feedback rows.

There is no database, authentication, video inference, Android application, cloud deployment, background job queue, or versioned REST API in the current implementation. Planning documents describe possible future work and are not shipped features.

## Architecture

```mermaid
flowchart LR
    Browser[Browser UI] -->|multipart upload| Flask[Flask app]
    Flask --> Preprocess[OpenCV preprocessing]
    Preprocess --> Model[RealLens model]
    Flask --> Heuristics[OpenCV edit heuristics]
    Model --> Response[JSON result]
    Heuristics --> Response
    Response --> Browser
    Browser -->|optional label| Feedback[CSV feedback storage]
    Feedback -->|manual request| Retrain[Model fine-tuning]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the request flow and trust boundaries. [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) records the current engineering limitations and release risks.

## Repository Layout

```text
app.py                    Flask routes, model, preprocessing, and feedback
templates/index.html      Browser UI and client-side upload workflow
static/style.css          UI styles and responsive layout
requirements.txt          Runtime Python dependency pins
tools/                    Manual diagnostics and maintenance utilities
pretrained/               Local model weights; ignored by Git
dataset/                  Tracked sample images used by manual tools
feedback_data/            Local feedback CSV; ignored by Git
uploads/                  Runtime uploads; ignored by Git
docs/                     Architecture and project documentation
```

The detailed file inventory is in [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).
Tool-specific usage and safety notes are in [tools/README.md](tools/README.md).

## Requirements

- Python 3.8 or later
- A compatible TensorFlow installation for the host platform
- A `pretrained/reallens.h5` weights file, produced by `python3 tools/train_reallens.py`

The weights are intentionally ignored by Git because model artifacts can be large. The application fails at startup with an explicit path message when the weights are missing. This repository does not claim a public model download source.

## Local Setup

```powershell
git clone <repository-url>
Set-Location Real-Lens-AI
python -m venv .venv
\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Train the model (or place existing weights at `pretrained/reallens.h5`), or point the app at another file:

```powershell
$env:MODEL_WEIGHTS_PATH = 'C:\path\to\reallens.h5'
python app.py
```

Then open `http://127.0.0.1:5000/`. The development server is started with Flask debug mode by the current entry point; do not expose it directly to the public internet.

## HTTP Routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Render the web interface |
| POST | `/upload` | Store an image, run inference, and return JSON |
| POST | `/feedback` | Store a correction for an existing uploaded image |
| POST | `/retrain` | Synchronously fine-tune the in-memory model from CSV feedback |

`POST /upload` expects a multipart field named `file`. Successful responses include `result`, `confidence`, `detected_edits`, and the server-issued `filename` used by feedback.

## Validation

The repository currently contains manual model and data scripts rather than a formal automated test suite. Cheap checks that do not require model inference include:

```powershell
python -m compileall -q -f -b .
python -m py_compile app.py
```

Model scripts require the local weights and can be expensive because TensorFlow loads the model. Their filenames describe their intended diagnostic scope; review them before running scripts that modify `app.py`.

## Privacy and Security Notes

- Uploaded images and feedback are stored locally and are not automatically deleted.
- Do not commit uploaded images, feedback CSVs, credentials, or model artifacts.
- Filename sanitization and a request size limit are enforced, but this is not a hardened public deployment.
- Feedback and retraining are not authenticated and should only be enabled in a trusted local environment.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change. Small, reproducible improvements are preferred over unverified model-performance claims.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
