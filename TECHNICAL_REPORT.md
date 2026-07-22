# Technical Report

## Scope

Real-Lens AI is a local image-classification demo. Its implemented path is Flask -> OpenCV preprocessing -> TensorFlow/Keras Meso4 inference -> JSON response, with local CSV feedback.

## Strengths

- The inference input shape and color conversion are explicit.
- Model weights are loaded from a configurable path rather than a machine-specific absolute path.
- Upload filenames are sanitized and request size is bounded.
- The frontend now displays the confidence value produced by the backend.
- Runtime artifacts are excluded from Git.

## Known Risks

### High priority

- The Flask entry point enables debug mode and is not suitable for direct public exposure.
- `/feedback` and `/retrain` have no authentication or authorization.
- User images and feedback remain on disk indefinitely.
- Model artifacts are not versioned or integrity-checked.

### Medium priority

- Model loading at import time makes startup expensive and prevents lightweight route tests without model files.
- CSV persistence is not concurrency-safe and does not provide schema or audit guarantees.
- Retraining runs synchronously inside an HTTP request and mutates the process-global model.
- There is no automated test suite, CI workflow, structured logging, or metrics.
- The returned confidence is a score-distance heuristic, not a calibrated probability.

### Low priority

- Configuration values such as the threshold and upload limit remain in application code.
- CDN dependencies are not pinned with local assets or an integrity policy.
- The diagnostic scripts can mutate `app.py`; they should be run only after reviewing their source.

## Recommended Next Steps

1. Add a formal test suite around pure preprocessing, upload validation, and route contracts using a mock model.
2. Separate configuration and model loading from route registration, with lazy loading for development tests.
3. Run behind a production WSGI server with debug disabled and add authentication for feedback/retraining.
4. Replace CSV feedback with a transactional store and move retraining to an isolated job.
5. Define a reproducible evaluation protocol before publishing any accuracy or latency numbers.
6. Add dependency auditing, CI, structured logs, and retention controls before public deployment.

No benchmark or performance claim is made here because the repository does not contain a reproducible evaluation report.
