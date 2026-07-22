# Architecture

## Runtime Flow

1. Flask imports `app.py` and builds the Meso4 model.
2. The model loads the path from `MODEL_WEIGHTS_PATH`, defaulting to `pretrained/Meso4_F2F.h5` relative to the repository.
3. `GET /` renders `templates/index.html` and `static/style.css`.
4. The browser submits an image to `POST /upload` as multipart form data.
5. The server sanitizes the filename, enforces the configured request size, stores the image under `uploads/`, and preprocesses it with OpenCV.
6. TensorFlow produces a scalar score. The current `0.620` threshold maps that score to `Edited` or `Real` and the distance from `0.5` is returned as a confidence-like value.
7. OpenCV heuristics independently report possible blur, sharpening, or brightness reduction signals.
8. The browser renders the JSON response and can submit a correction to `POST /feedback`.
9. `POST /retrain` synchronously reads valid feedback rows, fine-tunes the in-memory model, and writes a new ignored weights file.

## Boundaries

- **Presentation:** server-rendered HTML with inline browser JavaScript and CDN-hosted UI libraries.
- **Application:** Flask route handlers and model orchestration in `app.py`.
- **Inference:** TensorFlow/Keras Meso4 model with OpenCV preprocessing.
- **Heuristics:** OpenCV image statistics, not a second trained classifier.
- **Persistence:** local filesystem uploads and a CSV feedback file. There is no database.

## Current Constraints

- Model loading happens during module import, so startup requires a compatible local weights file.
- The development server runs with debug mode from the current entry point.
- Feedback and retraining have no authentication or queueing and are intended for trusted local use.
- Uploads and feedback are retained locally until manually removed.
- The repository does not include a production WSGI configuration, container, CI workflow, or observability stack.
