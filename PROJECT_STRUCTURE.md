# Project Structure

| Path | Role | Tracked |
| --- | --- | --- |
| `app.py` | Flask app, Meso4 architecture, preprocessing, inference, heuristics, feedback, and retraining | Yes |
| `templates/index.html` | Main web page and browser upload/feedback behavior | Yes |
| `static/style.css` | Responsive visual design | Yes |
| `requirements.txt` | Runtime Python dependency pins | Yes |
| `pretrained/` | Local H5 model weights required at runtime | Ignored |
| `dataset/` | Small tracked sample set used by manual diagnostic scripts | Yes |
| `uploads/` | Runtime image storage | Ignored |
| `feedback_data/` | Runtime CSV feedback storage | Ignored |
| `logs/` | Runtime log location reserved by the project | Ignored |
| `docs/ARCHITECTURE.md` | Implemented request and component flow | Yes |
| `CONTRIBUTING.md` | Change and validation expectations | Yes |
| `TECHNICAL_REPORT.md` | Engineering review and remaining risks | Yes |
| `tools/` | Manual diagnostics, model-analysis, and local maintenance utilities | Yes |
| `tools/README.md` | Tool categories, usage, and safety notes | Yes |
| `ANDROID_DEVELOPMENT_GUIDE.md` | Unimplemented Android planning notes | Yes |
| `SCALABILITY_ROADMAP.md` | Unimplemented future architecture notes | Yes |

The file named `project info` is an existing untracked local inventory and is intentionally left untouched.
