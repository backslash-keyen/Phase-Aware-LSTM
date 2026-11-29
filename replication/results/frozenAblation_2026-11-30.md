# What does training the phase layer add? Frozen-phase-layer ablation (2026-11-30)

CWL, 2 classes, DeepRNN source network (our threefry nets), target domain Fp1-Fz, folds 1-3
(Keyen's side-experiment rule). Same fold files, seeds and CWL_C2_PhaseAware options (20 epochs,
no shuffle, best validation) for every phase-slot run. Test accuracy, %.
Built by `replication/versions/frozenAblationReport.m` (queue jobs `frz_F1`, `frz_F3`, PC, MATLAB R2025b).

| version | phase layer | fold 1 | fold 2 | fold 3 | mean (SD) | sec/fold |
|---|---|---|---|---|---|---|
| notrigFastGC | trained | 64.4 | 62.8 | 59.6 | 62.30 (2.43) | ~340 |
| notrigFastGCFrozen | frozen at init | 63.0 | 61.2 | 60.7 | 61.61 (1.24) | ~192 |
| halfAngFastGC | trained | 63.3 | 62.3 | 61.6 | 62.42 (0.88) | ~328 |
| halfAngFastGCFrozen | frozen at init | 59.4 | 61.5 | 59.8 | 60.23 (1.11) | ~191 |
| lstmPhaseSlot | lstmLayer, phase-aware options | 61.2 | 63.2 | 61.4 | 61.91 (1.10) | ~103 |
| lstm (released row) | lstmLayer, DeepRNN options | 58.8 | 54.9 | 60.5 | 58.08 (2.84) | ~82 |

Trained minus frozen, paired by fold: notrig +1.4, +1.6, -1.1 (mean +0.7); halfAng +3.9, +0.8,
+1.8 (mean +2.2).

## The freeze holds in the saved nets

For every frozen fold net: largest learn rate factor on W1, W2, U, Q, b1, b2 is 0; b1 and b2 sit
at their exact init (distance 0 and 1.7e-7, single rounding); U and Q stay orthonormal (drift
1.5e-7). The trained nets moved: b distance up to 0.50 (notrig) and 0.55 (halfAng), orthogonality
drift 2.5 to 2.6. No run collapsed to one class.

## Reading

- On 3 folds, training the phase layer adds little: under 1 point for notrig, about 2 for
  halfAng, both inside the fold-to-fold spread. Most of the phase-aware result comes from a fixed
  random phase projection plus the DeepRNN layers after it, which train (the released code does
  not soft-freeze them).
- A plain lstmLayer in the same slot with the same options (61.9) is level with both trained
  phase layers. The released LSTM row is about 4 points lower, and on this evidence that gap is the
  training options, not the layer.
- This fits the synthetic test (both phase layers stay at chance on a task an lstmLayer learns):
  the phase layer's own training is not what carries the transfer.
- Three folds only. A 10-fold run would tighten the paired differences; not started.

The released LSTM reference is the threefry target branch (`_tgt_ours`, 27 Nov). Its fold 1 is
58.8, while the older 23 Nov run in `replication/results/fold_metrics.csv` has 61.4.

Fold-1 trained nets of the three new versions: `F:\plstm_saved\<version>\fold1.mat` (about 7 MB
each). Per-fold CSV: `frozenAblation_F3.csv` in the run tree's results.
