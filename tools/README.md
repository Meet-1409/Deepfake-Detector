# Development Tools

Run these from the repository root.

| Script | Purpose |
| --- | --- |
| `merge_datasets.py` | Link the downloaded datasets in `dataset_raw/` into `dataset/Real` and `dataset/Edited`. |
| `train_reallens.py` | Train the RealLens model from scratch, tune the threshold, and report held-out test results. |
| `calibrate_forensics.py` | Measure the forensic checks on a folder of originals and a folder of edited images. |
| `clean_feedback.py` | Back up and remove invalid local feedback rows. |
| `simple_test.py`, `test_*.py` | Older manual prediction diagnostics. |

Training writes `reallens.h5`, `threshold.txt` and `training_history.json` to `pretrained/`, which Git ignores.
