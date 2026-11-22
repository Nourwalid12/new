# Sentence-level recordings (future work)

Sign-level data lives in `dataset/custom/` and trains the current models.
This folder is reserved for recordings of COMPLETE sentences, for later research on
continuous sign recognition. Nothing here is used for training yet.

Planned layout:
    target_sentences.csv          the communication sentences the app can express today
    recordings/<template_id>/<signer>_<session>_<n>.mp4   full sentence video
    recordings/<template_id>/<signer>_<session>_<n>.json  per-frame landmarks + sign boundaries (start/end frame of each sign)
    metadata.csv                  signer, session, template_id, duration, fps, notes

The `esl_signing_order_hypothesis` column is a working assumption, to be corrected with
Deaf signers / an ESL reference before it is cited anywhere.
