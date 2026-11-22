# Random Forest – analysis of the first full run
**Run:** `asl/combined/reports/rf_run_20261116_234757` · trained 16 Nov 2026 by Yossef on his laptop (3.3 min)
**Models:** `asl/models/rf/asl_combined_rf.pkl` (5.4 MB) · `asl/models/rf/asl_wlasl_only_rf.pkl` (3.0 MB) — not connected to app.py
**All numbers below come from that run's files.** Every prediction is from a model that never saw the person it was tested on.

---

## 0. What was evaluated
| | |
|---|---|
| Clips | 592 = 292 WLASL (49 signers) + 300 friends (S02 Malak 60, S03 Nour 122, S04 Yakout 8, S06 Nader 110) |
| Left out | 2 clips with too few hand frames, 23 of Nour's "i" clips (index-finger, wrong handshape) |
| Signs | 37 (chance = 2.7 %) |
| Split | 53 signers in 5 groups (`splits.csv`); each round: 1 group test, 1 validation, 3 training; each friend in a different group |
| Models compared on the **same 592 test clips** | **A = WLASL-only training** · **B = WLASL + friends training** |
| Leakage check | **PASSED** – 0 shared signers between train/validation/test in all 10 rounds (`leakage_check.csv`) |

## 1. Overall performance (unseen signers)
| Test clips | Model | Clips | Correct | Wrong | Accuracy | Macro-P | Macro-R | **Macro-F1** | Weighted-F1 | Top-3 |
|---|---|---|---|---|---|---|---|---|---|---|
| All | A WLASL-only | 592 | 315 | 277 | 53.2 % | 0.563 | 0.635 | 0.539 | 0.521 | 75.0 % |
| All | **B combined** | 592 | **350** | 242 | **59.1 %** | 0.606 | 0.597 | **0.569** | 0.581 | **84.1 %** |
| WLASL signers | A | 292 | 201 | 91 | **68.8 %** | 0.686 | 0.670 | 0.655 | 0.668 | 88.0 % |
| WLASL signers | B | 292 | 191 | 101 | 65.4 % | 0.732 | 0.640 | 0.640 | 0.649 | 90.1 % |
| **Friends** | A | 300 | 114 | 186 | 38.0 % | 0.751 | 0.390 | 0.458 | 0.451 | 62.3 % |
| **Friends** | **B** | 300 | **159** | 141 | **53.0 %** | 0.628 | 0.456 | **0.506** | 0.567 | **78.3 %** |

Per friend (accuracy A → B): Malak S02 23.3 % → **38.3 %** · Nour S03 57.4 % → **63.1 %** · Yakout S04 12.5 % → **37.5 %** (only 8 clips) · Nader S06 26.4 % → **50.9 %**.

**Reading it:**
- On **your kind of user (webcam, home, the 4 friends)** adding your recordings raised accuracy from **38 % to 53 %** and top-3 from 62 % to 78 %. This is the main result.
- On **WLASL people** the combined model is slightly lower (68.8 → 65.4 %, −10 clips of 292). Small, but real: some WLASL-only signs got pulled toward signs your friends recorded a lot (see §5).
- WLASL-only performance on friends (38 %) is far below its performance on WLASL people (69 %): a model trained only on studio videos does not transfer well to webcam users.

## 2. Word-by-word (model B, combined)
Performance class by F1: **Excellent ≥ 0.85 · Good 0.70–0.85 · Moderate 0.50–0.70 · Poor < 0.50**; signs with < 5 test clips are marked "too few".
"Train/fold" = average training clips per round.

| Sign | Total (WLASL+friends) | Signers (friends) | Train/fold | Test | Correct | Wrong | Prec. | Recall | F1 | Class | Main confusion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tired | 7 (7+0) | 7 (0) | 5.6 | 7 | 7 | 0 | 1.00 | 1.00 | **1.00** | Excellent | – |
| eat | 12 (12+0) | 9 (0) | 9.6 | 12 | 11 | 1 | 0.85 | 0.92 | **0.88** | Excellent | thank you |
| wait | 54 (10+44) | 11 (2) | 40.0 | 54 | 49 | 5 | 0.79 | 0.91 | **0.85** | Good | want (4) |
| understand | 6 (6+0) | 6 (0) | 4.8 | 6 | 5 | 1 | 0.83 | 0.83 | 0.83 | Good | eat |
| can | 9 (9+0) | 7 (0) | 7.2 | 9 | 8 | 1 | 0.73 | 0.89 | 0.80 | Good | go |
| thirsty | 8 (8+0) | 8 (0) | 6.4 | 8 | 8 | 0 | 0.62 | 1.00 | 0.76 | Good | – |
| home | 7 (7+0) | 7 (0) | 5.6 | 7 | 6 | 1 | 0.67 | 0.86 | 0.75 | Good | ok |
| sick | 8 (8+0) | 8 (0) | 6.4 | 8 | 6 | 2 | 0.75 | 0.75 | 0.75 | Good | help, medicine |
| doctor | 10 (10+0) | 7 (0) | 8.0 | 10 | 8 | 2 | 0.67 | 0.80 | 0.73 | Good | headache, yes |
| yes | 36 (12+24) | 11 (1) | 25.6 | 36 | 28 | 8 | 0.68 | 0.78 | 0.73 | Good | bathroom (4), emergency (3) |
| thank you | 7 (7+0) | 7 (0) | 5.6 | 7 | 5 | 2 | 0.71 | 0.71 | 0.71 | Good | eat, stop |
| emergency | 49 (4+45) | 6 (2) | 35.2 | 49 | 35 | 14 | 0.66 | 0.71 | 0.69 | Moderate | **headache (11)** |
| no | 37 (11+26) | 11 (1) | 24.8 | 37 | 22 | 15 | 0.79 | 0.60 | 0.68 | Moderate | **water (10)** |
| i | 4 (4+0) | 4 (0) | 3.2 | 4 | 3 | 1 | 0.60 | 0.75 | 0.67 | too few | yes |
| want | 58 (9+49) | 10 (2) | 39.2 | 58 | 34 | 24 | 0.63 | 0.59 | 0.61 | Moderate | **wait (9)**, stop (5) |
| pain | 7 (7+0) | 6 (0) | 5.6 | 7 | 3 | 4 | 1.00 | 0.43 | 0.60 | Moderate | enough, headache, help |
| drink | 14 (14+0) | 10 (0) | 11.2 | 14 | 7 | 7 | 0.70 | 0.50 | 0.58 | Moderate | i (2) |
| bathroom | 9 (9+0) | 8 (0) | 7.2 | 9 | 5 | 4 | 0.56 | 0.56 | 0.56 | Moderate | yes (4) |
| headache | 9 (9+0) | 7 (0) | 7.2 | 9 | 9 | 0 | 0.38 | 1.00 | 0.55 | Moderate | (others predicted as headache) |
| please | 7 (7+0) | 7 (0) | 5.6 | 7 | 6 | 1 | 0.40 | 0.86 | 0.55 | Moderate | help |
| hello | 29 (4+25) | 5 (1) | 19.2 | 29 | 13 | 16 | 0.68 | 0.45 | 0.54 | Moderate | **emergency (7)**, worry (5) |
| fine | 9 (9+0) | 8 (0) | 7.2 | 9 | 4 | 5 | 0.67 | 0.44 | 0.53 | Moderate | help (2) |
| go | 13 (13+0) | 9 (0) | 10.4 | 13 | 5 | 8 | 0.71 | 0.38 | 0.50 | Moderate | can (3) |
| not | 7 (7+0) | 7 (0) | 5.6 | 7 | 3 | 4 | 0.60 | 0.43 | 0.50 | Moderate | yes (2) |
| water | 9 (9+0) | 8 (0) | 7.2 | 9 | 7 | 2 | 0.37 | 0.78 | 0.50 | Moderate | (no → water 10×) |
| hungry | 6 (6+0) | 6 (0) | 4.8 | 6 | 3 | 3 | 0.43 | 0.50 | 0.46 | Poor | help (3) |
| need | 6 (6+0) | 6 (0) | 4.8 | 6 | 2 | 4 | 0.67 | 0.33 | 0.44 | Poor | yes (3) |
| where | 7 (7+0) | 7 (0) | 5.6 | 7 | 5 | 2 | 0.29 | 0.71 | 0.42 | Poor | (ok → where 10×) |
| hospital | 7 (7+0) | 7 (0) | 5.6 | 7 | 3 | 4 | 0.38 | 0.43 | 0.40 | Poor | help (3) |
| me | 4 (4+0) | 4 (0) | 3.2 | 4 | 1 | 3 | 1.00 | 0.25 | 0.40 | too few | thirsty (2) |
| help | 37 (14+23) | 11 (2) | 29.6 | 37 | 16 | 21 | 0.34 | 0.43 | 0.38 | Poor | enough, hospital, sorry (5 each) |
| sorry | 7 (7+0) | 6 (0) | 5.6 | 7 | 3 | 4 | 0.33 | 0.43 | 0.38 | Poor | help (3) |
| medicine | 8 (8+0) | 8 (0) | 6.4 | 8 | 2 | 6 | 0.67 | 0.25 | 0.36 | Poor | doctor (2) |
| ok | 30 (6+24) | 7 (1) | 20.8 | 30 | 8 | 22 | 0.57 | 0.27 | 0.36 | Poor | **where (10)**, emergency (5), no (4) |
| enough | 25 (5+20) | 6 (1) | 20.0 | 25 | 7 | 18 | 0.41 | 0.28 | 0.33 | Poor | **want (8)**, help (6) |
| worry | 5 (5+0) | 5 (0) | 4.0 | 5 | 1 | 4 | 0.14 | 0.20 | 0.17 | Poor | wait (3) |
| stop | 25 (5+20) | 6 (1) | 20.0 | 25 | 2 | 23 | 0.15 | 0.08 | **0.10** | Poor | **help (7), want (7)**, hungry (4) |

Totals: Excellent 2 · Good 9 · Moderate 13 · Poor 11 · too few test clips 2.

### Per friend, per sign (accuracy, A WLASL-only → B combined)
| Friend | Sign | A | B | B mistakes |
|---|---|---|---|---|
| Malak S02 | emergency | 2/20 | **19/20** | hello 1 |
| | enough | 9/20 | 4/20 ↓ | want 8, help 6 |
| | stop | 3/20 | 0/20 ↓ | want 7, help 5 |
| Nour S03 | no | 23/26 | 13/26 ↓ | water 10 |
| | ok | 3/24 | 4/24 | where 9, emergency 5 |
| | wait | 11/24 | **24/24** | – |
| | want | 14/24 | **19/24** | stop 3 |
| | yes | 19/24 | 17/24 | bathroom 4, emergency 3 |
| Yakout S04 | help | 1/8 | 3/8 | enough 3, sorry 2 |
| Nader S06 | emergency | 2/25 | **13/25** | headache 11 |
| | hello | 11/25 | 10/25 | emergency 7, worry 5 |
| | help | 2/15 | 4/15 | hospital 5, sorry 3 |
| | wait | 7/20 | **19/20** | worry 1 |
| | want | 7/25 | 10/25 | wait 6, enough 3 |

## 3. Best-performing signs and why
**tired (1.00), eat (0.88), wait (0.85), understand (0.83), can (0.80).**
- **tired, eat, understand, can** – WLASL-only signs with a distinctive place on the body or a clear hand shape (eat: fingers to the mouth; understand: flick at the forehead). Caveat: tested only on 6–12 WLASL clips and **never on a webcam user**, so these scores may not hold for your users.
- **wait** – the clearest success of your recordings: two friends recorded it, it is a distinctive two-handed wiggle, and for each friend the model learned from the *other* friend → 24/24 (Nour) and 19/20 (Nader), up from 11/24 and 7/20 with WLASL only.
- **emergency** for Malak (19/20) – learned from Nader's emergency clips.
Pattern: signs recorded by **two** friends (wait, emergency, want) improved the most for an unseen friend.

## 4. Weak signs and why
| Sign | F1 | Most likely reasons (from the predictions and the clips) |
|---|---|---|
| **stop** | 0.10 | Only Malak recorded it, filmed **from the side** (camera at 90°): hand shapes look completely different from the frontal WLASL clips; only 5 WLASL clips. Predicted as help/want – signs with many webcam clips. |
| **worry** | 0.17 | 5 WLASL clips only; two hands circling in front of the face, close to wait/hello movements. |
| **enough** | 0.33 | One friend only; flat hand brushing over a fist ≈ help (fist on flat hand) → confused with want/help. |
| **ok / where** | 0.36 / 0.42 | WLASL "ok" is fingerspelled O-K; small finger-shape changes near the face that 16 time steps of hand landmarks capture poorly; "where" = index finger wagging → ok and where swap 10×. |
| **medicine, sorry, hospital, need, hungry** | 0.36–0.46 | WLASL-only, 6–8 clips each, no friend data; short movements on the palm/chest that look alike (sorry/help/hospital all at chest level). |
| **help** | 0.38 | Two friends, but both filmed **very close** (hands partly out of frame); help/hospital/sorry/enough share "one hand on the other". |
| **no** | 0.68 | Nour's "no" fell from 23/26 (WLASL-only) to 13/26 (combined), now predicted as **water** – see §5. |

## 5. Confusion analysis (actual test predictions, model B)
| True sign | Predicted as | Times | Test clips from |
|---|---|---|---|
| emergency | headache | 11 | friends (Nader) |
| ok | where | 10 | friends + WLASL |
| no | water | 10 | friends (Nour) |
| want | wait | 9 | friends + WLASL |
| enough | want | 8 | friends (Malak) |
| stop | help | 7 | friends + WLASL |
| hello | emergency | 7 | friends (Nader) |
| stop | want | 7 | friends (Malak) |
| enough | help | 6 | friends |
| help | hospital / sorry / enough | 5 each | friends |
| hello | worry | 5 | friends |
| want | stop | 5 | friends |
| ok | emergency | 5 | friends |
| wait | want | 4 | WLASL |
| bathroom ↔ yes | | 4 / 4 | WLASL / friends |

**Groups the model mixes up:**
1. *Hand near the head:* emergency – headache – hello – worry.
2. *Two hands in front of the body:* want – wait – stop – enough – help.
3. *Small finger shapes near the face:* ok – where – no – water.
4. *One hand on the other at chest level:* help – hospital – sorry – please – hungry.

**An important side effect – "webcam bias".** When a friend is tested, the other friends' clips are in training. Because each friend recorded only a few signs, webcam-looking clips are mostly *want, wait, help, emergency* in training, so an unfamiliar webcam movement is pushed toward those signs. Evidence: Malak's *enough* and *stop* got **worse** with the combined model (now predicted as want/help); Nour's *no* went to *water*; WLASL accuracy dropped slightly for worry, bathroom, sorry, hospital. **The cure is not fewer recordings but more friends recording the same, complete list of signs.**

## 6. Recording recommendations
**Key rule:** every friend records **the same full list**. Several signers per sign helps; a few signs per signer creates the bias in §5.
Recording conditions for everyone: **facing the camera, about 1 m away, whole upper body and both hands in the frame**, good light.

| Priority | Signs | Why | Suggested amount |
|---|---|---|---|
| **1 – re-record / add friends** | **stop, enough, ok, hello, no** | Poor or dropped on unseen friends; each recorded by only one friend; stop was filmed from the side | **2–3 more friends × 15–20 takes** each; Malak re-records *stop* from the front; Nader re-records *hello* and *help* from 1 m |
| **1** | **help** | Poor (0.38); both friends filmed too close | 2 more friends × 15–20 (from 1 m) |
| **2 – new signs for friends** | worry, medicine, sorry, hospital, where, need, hungry, pain | Poor on WLASL people and **no webcam data at all** | 3 friends × 15–20 |
| **2** | i, me | Only 4 WLASL clips each; Nour to redo *i* with the little finger | 3 friends × 15–20 |
| **3 – check on webcam users** | tired, eat, understand, can, thirsty, home, sick, doctor, thank you, yes, water, drink, go, fine, not, bathroom, please, headache | OK on WLASL, never tested on your kind of user | 2 friends × 10–15 |
| **No more for now** | **wait**; **emergency** (one more friend would be enough); **want** (one more friend) | 95–100 % for both friends (wait); improving with each new friend | – |

**Do we need more different signers?** Yes – this is the single biggest lever. With 4 friends, each sign has at most 2 webcam signers; the jump for *wait* and *emergency* (one extra friend → +25 to +85 points for the other friend) shows how much each new person is worth. Target: **at least 4–5 friends per sign**, including you (S01) and Badea (S05).

## 7. Is the test reliable?
- **No signer leakage:** confirmed in all 10 rounds (`leakage_check.csv`); validation people were also never in training or test.
- **Hyper-parameters chosen on validation only** (`chosen_settings.csv`); the test group was never used for choices.
- **Limitations (please mention in the thesis):**
  - The friend results come from **4 people**; 20–25 takes of one person are not 20 independent people. Per-friend numbers are reliable for *that person*, not yet for "users in general".
  - Per-sign F1 for WLASL-only signs rests on **4–14 test clips**: one clip more or less changes F1 by ~0.1–0.2. Treat differences under ~0.15 as noise.
  - 7 of 10 friend signs have only **one** friend, so for those the "combined" model had **no** webcam example of that sign when tested – their friend scores reflect transfer from WLASL only.
  - WLASL *i* and *me* have 4 test clips each – no conclusion possible.
  - Yakout: 8 clips – no conclusion possible.
- **Confidence is informative:** correct predictions have median confidence 0.38, wrong ones 0.26. Keeping only predictions with confidence ≥ 0.4 keeps 33 % of clips at 82 % accuracy; ≥ 0.3 keeps 53 % at 71 %. Useful later for an "غير معروف / not recognised" rule.
- Speed: 1.6 s to train the final model, 5.4 MB file; ~90 ms per sign in this test (includes Python/scikit-learn overhead; can be lowered for the Pi).

## 8. How to use this for SVM, LSTM and GRU
1. **Same split, same clips:** all models read `asl/combined/splits.csv` and the same 592 clips, so their numbers are directly comparable to this table.
2. **Main score for choosing a model:** macro-F1 and top-3 on **friends' clips** (your real users), then on WLASL clips. Not training accuracy, not overall accuracy alone.
3. **Watch the four confusion groups in §5.** LSTM/GRU see the order of movements, so they may separate *want* (pull toward you) from *wait* (wiggle), *emergency* (shake) from *headache* (twist at the forehead) – check exactly these pairs.
4. **Fight the webcam bias the same way in every model:** give each (signer, sign) group equal total weight, so 25 takes of one friend do not outweigh one WLASL person. Compare with/without for every model.
5. **Report uncertainty:** with this little data, two models that differ by less than ~3–4 points macro-F1 are a tie. The comparison script should include per-signer bootstrap confidence intervals.
6. **Keep the confidence analysis** for each model; the final app needs a rejection threshold for unknown signs.
7. **After the next recording round** (more friends, same full list): rebuild with `--new-split` and retrain **all** models on the new split.
