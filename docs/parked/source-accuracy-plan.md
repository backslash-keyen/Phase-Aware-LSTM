# PARKED: plan to raise the accuracy of the CWL source model

**Status (1 Dec 2026): parked by Keyen. Do not continue this line unless he asks.** Nothing here was run. Findings worth keeping: `get_trainingOptions.m` forces `Shuffle never` (overriding the DeepRNN options), and the source net is the last-iteration net with no best-validation selection. The test set is identical in all 10 folds, so a fold ensemble on test costs no training.

Written 27 Nov 2026. Plan only: nothing has been run and no code has changed. The paper replication stays the primary work, so this is for later.

## Where we start

- **Model.** `get_model_DeepRNN.m`: LSTM(128, sequence) → dropout 0.5 → BN → ELU → LSTM(64, last) → dropout 0.6 → BN → ELU → FC → softmax. Input is 61 channels × 500 raw samples (2 s at 250 Hz), one time step per sample.
- **Options.** `get_trainingOptions_DeepRNN_CWL.m`: Adam, LR 0.0029 dropped ×0.1 every 10 epochs, 30 epochs, batch 197, L2 0.0104, gradient threshold 82.4, `ValidationPatience Inf`, `OutputNetwork 'last-iteration'`.
- **Data.** 7 source subjects per fold (4 train, 3 val), test = subjects 14 + 15 (1192 trials, the same in all 10 folds). Pooled-session z-score + winsorize. The fold files store no subject or session IDs.
- **Accuracy.** 2-class 10-fold: val 67.95 / test 60.22 (threefry), HPC 67.23 / 60.20. 3-class: about 46.6 / 42.3. Per-fold SD is about 3 points.
- **Reference point.** On the same data and classes, Zhou et al. 2023 (IEEE TIM, LOSO, one session) report a 2-layer LSTM at 55–56%, while ShallowConvNet, EEGNet and even an SVM on features reach 66–74%. The protocol differs, so this isn't a target number. It does say that a raw-sample LSTM is the weak link, and that spectral or convolutional front ends are where most of the headroom is.

### Two things in the code worth knowing

1. **Shuffling is off.** The DeepRNN options set `Shuffle 'every-epoch'`, but `get_trainingOptions.m` then overrides it to `'never'`. `makeDatastore` shuffles once with `rng(1)`, so every epoch sees the same mini-batches in the same order.
2. **No model selection.** The net returned is the one after the last iteration. With the LR schedule, epochs 21–30 run at 2.9e-5 and change little. Validation is computed but never used to pick a checkpoint.

Both are kept as they are in the replication. They are cheap knobs for the improved model.

## Protocol for every experiment

- **3 folds only** (Keyen's rule for side experiments). Use folds 1–3 throughout, so each idea compares with the same per-fold baseline (threefry nets, already trained).
- **Choose on validation, report test once.** Test is only two subjects, so it's noisy. Adopt an idea only if it gains at least 2 points on the 3-fold mean of both val and test, and the change has the same sign on all 3 folds. Anything smaller is within seed noise.
- **Report per subject.** Accuracy per validation subject and per test subject (14, 15) tells us whether a gain comes from fixing the subject shift or from one lucky subject.
- **Variants, never edits.** Each idea is an opt-in variant with its own result id, like `freezeIntended`. The unchanged replication rows stay as they are.
- **Same preprocessing downstream.** Anything that changes the source input (alignment, filtering, resampling) must be applied in the same way to the Fp1–Fz target data. An improved source changes every transfer row, so those rows go in a separate, labelled table.
- **Confirm on 10 folds** only for the one or two winners, and only once Keyen asks.

## Ranked ideas

Gain = expected test-point gain on 2-class, my estimate from the literature and the code, not measured.

| # | Idea | Gain | Cost | Risk | Notes |
|---|---|---|---|---|---|
| 0 | **Diagnostics** (no training) | — | very low | none | From the saved fold results: train vs val accuracy (over- or underfitting?), per-subject and per-session accuracy on val and test. This decides whether to push regularisation or capacity. |
| 1 | **Fold ensemble on the test set** | +1 to 4 | very low, no training | low | The test set is the same in all 10 folds, so averaging the 10 fold models' softmax outputs on subjects 14 + 15 costs nothing. It yields one ensemble number, not a per-fold mean, so report it as its own row. |
| 2 | **Adaptive BN** (re-estimate both BN layers' statistics on each test subject's unlabelled trials) | +1 to 3 | very low, eval only | low–med | Directly targets the subject shift, with no retraining. It's transductive (it uses unlabelled test trials), so label it as such. |
| 3 | **Shuffle every epoch + keep best-validation net** | 0 to +2 | very low | low | Two option changes. Val becomes the selection set, so val is optimistic from here on and test is the honest number. |
| 4 | **Per-subject (or per-session) alignment**: Euclidean alignment (He & Wu 2019), each trial whitened by its subject-session mean covariance | +2 to 6 | low–med | med | The best-supported fix for cross-subject shift. It needs subject and session IDs, which the fold files lack. They can be recovered by rerunning the fold builder's `rng(i); randperm(13)`. Build new fold folders under a variant name; never touch the source folds. The test subjects need their own unlabelled trials (transductive) or a running-mean version. Run it next to the per-session z-score test already underway, so the two are compared on the same folds. |
| 5 | **Spectral ceiling check**: log band power (theta, alpha, beta, per channel) + LDA/logistic, and covariance + Riemannian tangent space + logistic | tells the ceiling | low | none | Not a replacement for the source net. It says how much the LSTM leaves on the table. Riemannian methods won the NEC21 competition. A few minutes of CPU. |
| 6 | **Shorter input sequences**: anti-alias and decimate by 2–5 (500 → 100–250 steps), or feed band-power envelopes at ~25 Hz | +1 to 5 | low–med | med | An LSTM over 500 raw steps struggles. Workload information sits below 30 Hz. Also 2–5× faster training. Caveat: the phase-aware layer works on raw-signal phase, so the target side has to follow the same input and the paper's premise gets weaker with envelopes. Decimation keeps phase; envelopes don't. |
| 7 | **Augmentation**: random 1.6 s crops (average over crops at test), amplitude scaling, channel dropout, small noise, within-class mixup | +1 to 3 | med | low | Needs a transform datastore. Crops pair well with #6. |
| 8 | **Use all 7 source subjects for the final fit**: pick the epoch count on the 4/3 split, then retrain on all 7 | +1 to 3 | low | low | More subjects is the main lever in cross-subject work. Target subjects stay out of the source folds (the fold-builder rule). Val then can't be reported for the refit, so report test only. |
| 9 | **Convolutional front end**: temporal conv + depthwise spatial conv (EEGNet-style) before the LSTM stack, or EEGNet itself as the source | +3 to 8 | med | med–high | Closes the gap that Zhou et al. show between LSTM and CNNs. The released code already has an EEGNet source path (`define_layerArchitecture.m`). The projection heads output 61-channel sequences, so they should plug into any 61 × T source, but that needs checking. It moves away from the paper's DeepRNN, so it's a separate row. |
| 10 | **Seed ensemble** (3–5 seeds per fold, average softmax) | +1 to 2 | med (3–5× compute) | low | Stacks on top of anything above. |
| 11 | **Regularisation sweep** (dropout, L2, LR schedule) | 0 to +2 | med | low | Only if #0 shows clear over- or underfitting. The current values were tuned once, already heavy on dropout and L2. |
| 12 | **Subject-adversarial training** (DANN with subject labels) | +1 to 4 | high | high | Needs a custom `dlnetwork` training loop. Only if #2 and #4 show the shift is the main problem and they don't close it. |
| — | **Pretrained foundation models** (LaBraM, EEGPT) | ? | — | — | Being scouted in a separate thread. They would replace or sit in front of the source encoder (as frozen feature extractor + small head), with the same 3-fold protocol. Check the input contract first: their channel sets, sampling rate and window length. |
| — | **More source data** (COG-BCI) | — | — | — | Not now (Keyen). |

## Suggested order

1. **Free checks first**: #0, #1, #2. No training, about an hour all told. They tell us whether the gap is subject shift (then #2 and #4 pay most) or model capacity (then #6 and #9).
2. **Cheap training changes**: #3, then #4 next to the per-session z-score result. About 3 folds × 4.5 min per cell.
3. **Ceiling check** #5 to size the remaining gap.
4. **Input and model**: #6, then #7, then #9, each on top of the best so far.
5. **Finish**: #8 and #10 on the winning setup, then a 10-fold confirmation if Keyen wants it, then rerun the transfer rows from the new source as a separate table.

Rough budget for steps 1–4: 12–15 cells × 3 folds × ~5 min ≈ 3–4 hours of PC time, run one job at a time under the shared MATLAB lock.

## 3-class

The same plan applies. Run it only after the 2-class order is settled, since 3-class is on hold. The NEC21 retrospective puts cross-session 3-class near 54% at best, so expectations are lower.
