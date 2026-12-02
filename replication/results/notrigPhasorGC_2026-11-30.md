# notrigPhasorGC: unit-phasor feedback (2026-11-30)

Named version `notrigPhasorGC` (variant `notrigPhasorGC`): notrigFastGC (PR 23) with the fed-back
phase atan2(c) replaced by u = c/sqrt(|c|^2 + eps^2), eps = 0.3; Q is 4H x 2H on [Re u; Im u]; the
gradient cap 1.25 is kept. Experiment `cwl_N2_target-domain_DeepRNN_phase-lstm__notrigPhasorGC`:
CWL 2-class DeepRNN target, Fp1-Fz, our threefry source nets, tuned CWL C2 phase-aware options
(20 epochs, no shuffle), threefry, master seed 0, the same folds and seeds as notrigFastGC.
MATLAB R2025b, GTX 1650. Queue jobs `npgc_check`, `npgc_diag`, `npgc_diag2`, `npgc_F1`, `npgc_F10`.

## Checks (`checkNotrigPhasorGC`, against the autodiff reference `notrigPhasorRef`, eps 1)

Y, states and gradients within 2e-15 (double, CPU and GPU, T 20 and 100); finite differences
within 4e-7; every gradient capped to 1.25 with cosine 1; one forward+backward at H 30, B 161,
T 500 on the GPU 0.68 s against 9.4 s for autodiff (14x).

## The eps floor decides whether the recurrence is stable

Pre-cap gradient norm of the phase layer for one minibatch of the synthetic phase task (H 30,
T 500, single, initial weights) and the synthetic task itself (`diagPhasorTrain`: the
diagHalfAngTrain task, 60 epochs, tuned options):

| layer in the phase slot | grad norm at init | held-out | largest pre-cap norm in training |
|---|---|---|---|
| lstmLayer | - | 88.2 | - |
| notrigFastGC (atan2) | 4e4 | 50.6 | 1e10 |
| phasor eps 1e-6 | NaN (overflow) | 70.8 | overflow |
| phasor eps 0.01 | NaN (overflow) | 71.7 | 7e37 |
| phasor eps 0.1 | 9e18 | 70.8 | 2e19 |
| **phasor eps 0.3** | **1.0** | **97.8** | **0.73** |
| phasor eps 1 | 0.18 | 93.8 | 0.14 |
| phasor eps 3 | 0.10 | 87.6 | 0.07 |

With eps <= 0.1 the recurrence is chaotic from the initial weights: two evaluations that differ
only by rounding drift apart within 100 steps. Replacing atan2 by c/|c| alone does not fix the
explosion; the floor does. For |c| >> eps, u is the unit phasor; for small |c| it is ~c/eps.

## CWL, test accuracy (%)

| fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | mean (SD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| notrigPhasorGC | 60.91 | 62.84 | 59.23 | 61.91 | 61.75 | 60.15 | 63.42 | 53.36 | 53.19 | 64.26 | 60.10 (3.89) |
| notrigFastGC | 64.43 | 62.84 | 59.65 | 63.00 | 61.16 | 63.17 | 63.09 | 61.74 | 62.00 | 59.65 | 62.07 (1.56) |

Fold 1 reran bit for bit (60.91 twice). About 6.4 min per fold.

**Fold 9 did not train:** train 54.7%, validation 54.5%, test 53.2%. Fold 8 trained (train 75.5,
validation 71.9) but does not transfer to the test subjects (53.4). Without those two folds the
other eight are in notrigFastGC's range. Fold 9 is an untrained net and should not be read as a
result of the version.

## The phase layer trains

Fold 1 pre-cap gradient log (every call, `PLSTM_GRADLOG`, saved with the net): iterations 1-40 run
1e6-4e8 (H 61 is twice the synthetic layer, so eps 0.3 starts near the chaotic edge), then the
median settles to 1-5 with peaks under 1e3, finite throughout. notrigFastGC stays at 1e20+ and is
capped on every call. `npgcProbe` on all 10 nets: b1 moved 0.19-0.37 and the used b2 rows
0.07-0.13 from their exact init, U and Q lost orthonormality (drift 1.5-2.5 and 3.1-4.3); the
unused b2 rows stay exactly at init in every fold.

## Saved

`F:\plstm_saved\notrigPhasorGC\`: `fold1.mat` (trained net, 7 MB), `fold1_gradnorms.txt`, and
`fold1_run1_nolog.mat` (the identical first run). Follow-up: named version `notrigPhasorGCe1`
(eps 1), fold 1 then 10 folds if it beats 60.91%.
