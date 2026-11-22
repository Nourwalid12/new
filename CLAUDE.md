# Sign Language Recognition — notes for Claude

Graduation project: real-time sign language recognition (Egyptian Sign Language + ASL)
from a webcam, turned into Arabic/English sentences. Windows laptop, Python.

## How it works
- `app.py` — Flask web app (http://127.0.0.1:5000). Webcam → MediaPipe Hands → features → model → sign.
  - Static signs: `sign_model.pkl`. Dynamic (moving) signs: `sequence_model.pkl` (20-frame windows, 144 features).
  - `PORTAL_ONLY=1` runs only the recording portal.
- `features.py` — feature extraction shared by collection, import and the live app. Keep them in sync.
- `sentence_builder.py` — turns recognised signs into a sentence using scenario templates.
  Never reorder/delete signs or add content words the user did not sign.
- `portal.py` — remote recording portal (`/portal`), friends record ASL videos via a cloudflared link.
  Started with `run_portal_public.bat`; restart app only with `restart_app.bat`.
- `templates/` + `static`-style files — web pages.

## Data collection & training
- Egyptian words: `collect_sequence_data.py --signer S01` → `dataset/custom/`
- Video datasets: `import_video_dataset.py` → `esl_words.csv` / `esl_words_meta.csv`
- Train word model: `train_word_model.py` (splits BY VIDEO — honest score).
  Avoid `train_sequence_model.py` for reporting accuracy: its random split leaks and shows fake ~100%.
- ASL pipeline: `asl/pipeline/step0…step7`, all settings in `asl/pipeline/config.py`.
  Run from this folder, e.g. `python asl\pipeline\step1_inspect.py`. Outputs go to `asl/combined/` and `asl/models/`.
  Splits are by signer (`asl/combined/splits.csv`) — keep it that way.

## Do NOT touch (ask first)
- Recorded data: `dataset/`, `*.csv` datasets, `asl/combined/`, the zip files, `../../Egyptian Sign Language/`.
- Trained models: `*.pkl`.
- Secrets: `dataset/asl_remote/.flask_secret`, `dataset/asl_remote/admin_secret.txt`, `portal.db`.

## Working rules
- No git yet; old versions are kept as `*.bak` files. Before a big edit, make a backup the same way
  (or suggest `git init`).
- Test changes by running `python app.py` and checking the page, not only by reading code.
- Explain things simply — the user prefers short, plain explanations.
