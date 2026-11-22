# Round 2: how we'll know if it helped

**Baseline (frozen):** `asl/combined/baseline_round1/`. This is a copy of run `rf_run_20261116_234757` plus its model, splits, manifest and exclude list. Nothing in it gets edited.

## The question

Does adding round-2 recordings make the model better at recognising **people it has never seen**? Training accuracy and "it works on me" don't count.

## Step 1 — Check the labels before anything is trained

- Make one contact sheet per friend per sign, the same way as `asl/label_check/`, and compare it with the reference clip in `static/asl_ref/<sign>.mp4`.
- Any wrong takes get added to `asl/combined/exclude.csv` with a reason. Nothing is deleted.
- Once a person's new clips for a sign are good, list their old problem takes in exclude.csv so the old and new versions don't get mixed:
  - Malak: side-view `stop`
  - Nader: too-close `hello` and `help`
- Add the 10 new signs to `VERIFIED_PORTAL_SIGNS`: worry, medicine, sorry, hospital, where, need, hungry, pain, i, me. *(Yossef approves this list first.)*

## Step 2 — Test on two people the model has never seen (the main test)

Yossef (S01) and Badea (S05) have **no** round-1 clips, so they make a clean unseen-signer test.

| Model | Trained on | Tested on |
|---|---|---|
| Baseline (round 1) | round-1 data | all S01 + S05 clips |
| Round 2 | round-1 + round-2 data **from S02, S03, S04, S06 only** | the same S01 + S05 clips |

Both models are tested on exactly the same clips, so the comparison is fair. S01 and S05 must never be in training for this test.

## Step 3 — Same-split A/B check (does it also help the existing friends?)

- Make one new signer split that includes S01 and S05 (`--new-split`).
- Train twice on that split: **(a)** without the round-2 clips, **(b)** with them.
- Score both on the same test clips.

## What we report (for both tests)

- Macro-F1 and top-3 accuracy on **friends' clips**, for the 16 round-2 signs
- The same numbers per friend
- Per-sign F1 for stop, enough, ok, hello, no, help (the targets)
- How often these confusion pairs happen:
  - stop→help
  - stop→want
  - ok→where
  - no→water
  - enough→want
  - hello→emergency
- **WLASL non-regression:** accuracy on WLASL test clips must not drop by more than about 3 points
- 95% confidence interval from a signer bootstrap (resampling whole people, not clips)

## Success criteria (fixed now, before seeing results)

1. Macro-F1 on unseen friends (S01 + S05) rises by **at least 0.10** over the baseline, and the bootstrap interval for the gain stays above 0.
2. At least 4 of the 6 priority signs improve.
3. WLASL accuracy stays within 3 points of the baseline.

If any of these fail, we report that honestly and look at why (labels, camera setup, or model type) before collecting more data.

## Order

Recording → label check (Step 1) → Yossef approves the dataset → Step 2 → Step 3 → report.

**Don't retrain before approval.**
