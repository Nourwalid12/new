"""
config.py - every path and setting for the combined ASL pipeline, in one place.
Edit this file, not the step scripts.

Run all steps from the PROJECT folder (the one that contains app.py), e.g.
    python asl\\pipeline\\step1_inspect.py
"""
import os

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Sources (READ-ONLY: the pipeline never writes to these) ───────────────────
WLASL_ZIP     = os.environ.get("ASL_WLASL_ZIP") or os.path.join(os.path.expanduser("~"), "Downloads", "archive.zip")   # the 5.2 GB WLASL download (set ASL_WLASL_ZIP to use another path)
PORTAL_DB     = os.path.join(PROJECT, "dataset", "asl_remote", "portal.db")
PORTAL_VIDEOS = os.path.join(PROJECT, "dataset", "asl_remote", "videos")
VOCAB_CSV     = os.path.join(PROJECT, "asl", "asl_vocab.csv")                     # gloss -> Arabic/English

# ── Everything the pipeline creates goes under here ───────────────────────────
OUT        = os.path.join(PROJECT, "asl", "combined")
VIDEOS     = os.path.join(OUT, "videos")          # COPIES of selected clips: videos/wlasl/..., videos/portal/...
LANDMARKS  = os.path.join(OUT, "landmarks")       # one .npz per clip
REPORTS    = os.path.join(OUT, "reports")
MANIFEST   = os.path.join(OUT, "manifest.csv")    # one row per clip: source, signer, gloss, label, paths, md5
VALIDATION = os.path.join(OUT, "validation.csv")
EXCLUDE    = os.path.join(OUT, "exclude.csv")     # you can list clip_ids to drop (column: clip_id, reason)
MODELS     = os.path.join(PROJECT, "asl", "models")
MODEL_OUT  = os.path.join(MODELS, "asl_combined_model.pkl")   # (old name, not used by step 5+)
SPLITS     = os.path.join(OUT, "splits.csv")    # signer -> fold; created once by step 5, reused by every model

# ── Labels ────────────────────────────────────────────────────────────────────
# WLASL stores IDENTICAL video files under these pairs of glosses (found by md5 on 15 Nov),
# so they are one sign: merge them. Nothing else is merged.
MERGE = {"toilet": "bathroom", "hurt": "pain", "food": "eat"}

# ── Validation thresholds ─────────────────────────────────────────────────────
MIN_FRAMES        = 15      # fewer decodable frames -> unusable
MIN_DURATION_S    = 0.5
MAX_DURATION_S    = 8.0
MIN_HAND_FRAMES   = 8       # after landmark extraction: frames with a detected hand

# ── Landmark extraction ───────────────────────────────────────────────────────
MP_MODEL_COMPLEXITY = 1     # 1 = more accurate (offline); the live app may use 0
MP_MIN_DETECTION    = 0.5
FLIP_LIKE_APP       = True  # app.py mirrors the webcam; mirror every clip the same way

# Portal signs whose recordings were visually checked against WLASL (16 Nov, asl/label_check/).
# Portal clips of any other sign are NOT used until checked. Nour's index-finger "i" is in exclude.csv.
VERIFIED_PORTAL_SIGNS = {"emergency", "enough", "hello", "help", "no", "ok", "stop", "wait", "want", "yes",
                         # round 2 (17 Nov): checked clip by clip, see asl/round2/check_log.md
                         "worry", "medicine", "sorry", "hospital", "where", "need", "hungry", "pain", "i", "me"}

# Round 2: clips uploaded under the wrong sign (recording_id -> correct label or EXCLUDE). Applied by step 2.
RELABEL = os.path.join(PROJECT, "asl", "round2", "relabel.csv")

# Round 2 test: signers the NEW model must never see in step 6 (Badea S05 recorded only for testing; S01 = Yossef).
HOLDOUT_SIGNERS = {"P_S05"}   # 19 Nov: Yossef (S01) recorded round 3 for TRAINING (he does the live demo); Badea stays the test person
# Signs taken OUT of the dictionary (18 Nov, Yossef): their clips stay on disk but are not trained or tested.
# ("pain" also covers WLASL "hurt", which is merged into it.)
REMOVED_SIGNS = {"worry", "pain"}
ROUND2_SIGNS = ["stop", "enough", "ok", "hello", "no", "help", "medicine", "sorry",
                "hospital", "where", "need", "hungry", "i", "me"]
BASELINE_MODEL = os.path.join(OUT, "baseline_round1", "asl_combined_rf_round1.pkl")   # frozen round-1 model

# Performance classes for the per-sign report (F1 on unseen signers)
PERF_CLASSES = [(0.85, "Excellent"), (0.70, "Good"), (0.50, "Moderate"), (0.0, "Poor")]

# ── Features / training ───────────────────────────────────────────────────────
T_STEPS              = 16   # every sign is resampled to 16 time steps
MAX_PER_SIGNER_SIGN  = 20   # cap takes per (signer, sign) so 25 webcam takes don't swamp 1 WLASL clip
MIN_SIGNERS_PER_SIGN = 2    # a sign needs at least this many different signers to be trained/evaluated
RANDOM_SEED          = 42
N_FOLDS              = 5    # signer-grouped cross-validation folds
RF_TREES             = 500
