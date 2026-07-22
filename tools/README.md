# Development Tools

These scripts are manual development utilities, not part of the Flask runtime and not a formal automated test suite. Run them from the repository root so their existing relative paths resolve correctly:

```powershell
python tools/simple_test.py
python tools/simple_model_test.py
python tools/final_test.py
```

## Categories

- `analyze_weights.py`: inspect H5 weight-file structure.
- `model_bias_analyzer.py`, `optimize_f2f_model.py`, and `fix_model_bias.py`: investigate score distributions and threshold/model choices.
- `clean_feedback.py`: back up and remove invalid local feedback rows.
- `emergency_fix.py`: historical prediction-logic repair utility; review changes carefully before running because it edits `app.py`.
- `simple_*.py`, `test_*.py`, and `final_test.py`: manual model, preprocessing, and dataset diagnostics.

Most model-related utilities require local weights under `pretrained/` and can be resource-intensive. They may write local feedback or model artifacts, which are excluded by `.gitignore`.
