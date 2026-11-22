# Round 2 label check log

## Check 1 — 17 Nov 2026 06:40 (602 clips: S03 202, S05 400)
Method: 6 random clips per (signer, sign), 2 frames each, plus close-ups for doubtful signs.
Sheets: asl/label_check/round2/check/. Nothing excluded yet.

| signer | sign | clips | verdict |
|---|---|---|---|
| S03 | i | 36 | OK - little finger (MediaPipe hand 100%) |
| S03 | help, enough, sorry, stop, where, me, worry, ok | 35/23/23/24/27/14/1/4 | OK |
| S03 | medicine | 15 | CHECK - finger into palm may be index, not middle |
| S05 | enough, hello, help, hospital, hungry, need, ok, pain, sorry, stop, where, me, medicine | 20-30 each | OK |
| S05 | worry | 25 | PROBLEM - big circles at chest level, should be small, in front of forehead -> redo |
| S05 | no | 25 | PROBLEM - some clips done with BOTH hands -> redo with one hand (two-handed takes to exclude) |
| S05 | i | 28 | UNSURE - some clips look like index finger -> confirm with Badea |

## Check 2 — 17 Nov 2026 14:10 (727 clips total; 125 new)
| signer | sign | new clips | verdict |
|---|---|---|---|
| S03 | hello | 24 | OK |
| S03 | ok | 25 | OK (extra - ok was already done) |
| S03 | no | 18 | OK (extra - no was already done) |
| S03 | worry | 11 | OK - both hands circle in front of forehead |
| S05 | no (redo) | 25 | Sign now one-handed = correct. BUT recorded lying down with the other hand on his head; MediaPipe counts that resting hand as a 2nd hand in 4 of 7 sampled clips (93-99% of frames) -> noisy |
| S05 | i (redo) | 22 | Little finger = correct. Same lying-down pose; 1 of 6 sampled clips has the resting hand detected |
| S05 | worry | 0 | redo still missing |
Still missing from S03: hospital, need, hungry, pain (20 each), medicine +5, me +6, worry +9.

## Check 3 — 17 Nov 2026 14:20 (S05 "i" redo #2, 15 clips uploaded 14:12-14:13)
- Little finger up = correct. Lying in bed, phone above, other hand out of view.
- MediaPipe on all 15: hand found 100% of frames in 14 clips (74% in S05_i_431cfd7e); second hand ~0% -> clean.
- Verdict: ACCEPT. Together with the clean clips of the 14:04-14:07 batch, S05 "i" is complete.
- Original 28 "i" clips (01:xx-02:33, some index finger / both hands) -> to exclude when building the dataset.
- Still open for S05: "no" (redo with resting hand away from head), "worry" (3 new clips at 14:07, not yet checked).

## Check 4 — 17 Nov 2026 14:25 (S05 "no" redo #2, 15 clips uploaded 14:14-14:16)
- One hand, index+middle snap onto thumb = correct. Lying in bed again, resting hand away from head.
- MediaPipe all 15: hand found 85-100% of frames; extra 2nd hand mostly 0-3%. Small noise in S05_no_789809a1 (29%) and S05_no_919a34a5 (12%).
- Verdict: ACCEPT 13 clean + 2 borderline. With the clean clips from the 13:58 batch, S05 "no" reaches 20+.
- Original 25 "no" clips (01:39-01:45, some two-handed) -> exclude. 13:58 batch: keep only clips without the head-resting second hand (decide automatically from MediaPipe at landmark stage).
- Still open for S05: worry (3 new clips).

## Check 5 — 17 Nov 2026 21:05 (1212 clips total; new since 14:17: S02 210, S03 66, S06 126)
Sheets: asl/label_check/round2/check3/
| signer | sign | new | verdict |
|---|---|---|---|
| S02 | hello, help, hospital, i, me, need, no, pain, sorry, where | 20 each | OK |
| S02 | stop | 10 | OK - now from the FRONT (fix done); 10 more needed |
| S03 | hungry 20, need 20, me 10, pain 14, worry 2 | | OK |
| S06 | worry 25, where 17, me 25 | | OK (me = hand on chest) |
| S06 | i | 25 | PROBLEM - ~6 clips with BOTH hands raised (2,3,7,13,14,17); finger unclear (index vs little) -> ask/redo |
| S06 | ok | 34 | PARTLY - first ~13 clips = index finger up/wiggle (not O-K) -> exclude; clips 14-34 = O then K (sideways) -> OK |

## Check 6 — 17 Nov 2026 21:20 — S06 "sorry" contains HELLO clips
41 clips uploaded as "sorry": 17 real SORRY (1-13, 32, 34, 36, 38), 23 are HELLO (15-31, 33, 35, 37, 39-41), 1 empty (14).
Recorded in asl/round2/relabel.csv (nothing changed in the database or video files). Grid: check3/S06_sorry_all.jpg, numbering in check3/S06_sorry_index.txt.

## Check 7 — 17 Nov 2026 21:25 — S04 Yakout (first round-2 upload, 72 clips)
help 20, ok 21, hello 20, stop 11 - all checked (every clip, 3 frames each + 3 timelines). All OK.
Good framing: about 1 m, upper body + both hands visible, plain wall. help now from distance (fix done).

## Check 8 — 17 Nov 2026 21:40 — S06 Nader batch 21:02-21:31 (157 clips)
| sign | new | verdict |
|---|---|---|
| stop 20, enough 20, help 16, hungry 20, medicine 15, need 17, sorry 3 | | OK (help now at good distance - fix done) |
| hello | 21 | MIXED - clips 1-11 are SORRY (fist on chest), 12-21 HELLO -> relabel 1-11 to sorry |
| no | 25 | MIXED - clips 1-8 open hand waving at head level (not NO) -> exclude; 9-25 index+middle snap = OK (held high, acceptable) |
Relabel/exclude written to asl/round2/relabel.csv.

## Check 9 — 17 Nov 2026 21:50 — S04 Yakout batch 2 (146 clips)
stop 23, no 20, hungry 20, sorry 22, i 20 (little finger), need 21, me 20 -> all OK (every clip viewed, 3 frames each + zooms).
MediaPipe sample (7 no + 7 i): hand found 65-100% of frames (no) / (i); a few clips have the hand near the frame edge. Acceptable.
Yakout now has 10 signs; missing: enough, worry, medicine, hospital, where, pain.

## Check 10 — 17 Nov 2026 22:00 — final check before training
S02 enough 20, hungry 20, medicine 20, ok 20; S04 enough 20, where 21; S05 worry 3 (new, in front of forehead) -> all OK.
Total round-2 clips: 1738. Exclusions (182) in asl/combined/exclude.csv, relabels in asl/round2/relabel.csv.

## Check 11 — 18 Nov 2026 20:30 — round 3 (session Su3yjyZC): only S01 Yossef so far (typed ID "s01")
hungry 20, hospital 20, hello 20 -> OK (hungry: camera close, head cut, hands visible).
medicine 20 -> PROBLEM: hands very close to the lens; MediaPipe sample: 2 of 4 clips found a hand in 0-11% of frames -> redo from ~1 m.
ok 0 (not recorded). Other friends: nothing yet.
step2 now upper-cases signer IDs ("s01" -> P_S01).

## Check 12 — 19 Nov 2026 06:30 — round 3 (Su3yjyZC)
S02 Malak: hungry, medicine, hospital, ok, hello 20 each -> OK (+ pain 20, sign removed, ignored)
S03 Nour : hungry, medicine, hospital, ok, hello 20 each -> OK (+ pain 4, ignored)
S05 Badea: hungry, medicine, hospital, ok, hello 20 each -> OK, mostly sitting upright (test person only) (+ pain 20, ignored)
Sheets: asl/label_check/round3/. Still missing: S04 Yakout, S06 Nader, S01 medicine redo + ok.

## Check 13 — 19 Nov 2026 14:15 — S01 Yossef round 3
ok 20: clips 13-20 = clear O then K -> OK; clips 1-12 = hand held at the mouth the whole clip, no K -> excluded (exclude.csv). MediaPipe 99-100%.
pain 20 -> ignored (sign removed). medicine redo: not recorded yet (bad 20:30-check clips will be dropped by step 4 if hands are not found).
- 14:20: S01 12 new OK clips all correct (O then K, sitting up); 6 were uploaded under MEDICINE -> relabelled to ok in relabel.csv. S01 ok usable = 8 + 12 = 20. Medicine redo still missing.
- 14:25: S01 medicine redo 20 -> correct, ~1 m, MediaPipe 100% hand / 95-100% both hands. Old 18-Nov medicine (20, too close) excluded. S01 round 3 complete.

## Check 14 — 21 Nov 2026 01:30 — round 4 letters (session 3NPLsUpP), 302 clips
Recorded: S02 Malak 134 (all 26, complete), S05 Badea 141 (all 26; N only 4), S01 Yossef 27 (A-I only). Nour/Yakout/Nader: none.
Letter model (ASL-HG, v2 hints, RF) tested on these webcam clips (5 frames per clip, averaged; nobody here is in its training data):
  per person: S01 78% (top-3 89%), S02 65% (87%), S05 59% (72%, 12 clips no hand found)
  all letters except J/Z: 72.2%, top-3 90.1%  (dataset photos, unseen volunteers: 92.5%)
  perfect: B I K L R U V W X Y; weak: J 0/19, Z 1/20 (moving letters, still frames), O 5/19 (->C), S 7/24 (->N), P 2/6, Q 2/6, E 10/16, T 11/16, M 18/26, N 10/14
- 14:25 S01 round-4 T..Z (34 clips) shifted by one letter -> relabelled T->S, U->T, V->U, W->V, X->W, Y->X, Z->Y (relabel.csv). Z still missing for S01.

## Check 15 — 22 Nov 2026 13:30
- S06 Nader round 3: hello 20, hungry 20, hospital 20, medicine 21 (+ ok 20 on 21 Nov) -> OK (visual). Round 3 complete. (+pain 20, ignored)
- S03 Nour round 4: all 26 letters x3 (no extra 10 for hard letters). Letter model on her clips: 48/73 = 66% (no J/Z).
  perfect A-L, R, U, V, W, J; wrong: M->C/S, N->M, P->Q/H/M, Q->L, S->E, T->N, X->L, Y->I, Z->L/G
- S06 Nader round 4: A-E only (21 clips), letter model 86%.
- S04 Yakout: nothing yet. Relabel (74 clips) NOT yet applied (no relabel_applied.csv).
- 22 Nov 13:35 S01 Z redo: 10 new clips, index finger drawing in the air -> OK (half-lying). 2 old shifted 'z' clips excluded.
