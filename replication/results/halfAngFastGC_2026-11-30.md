# halfAngFastGC, 10 folds (2026-11-30)

Named version `halfAngFastGC` (fast half-angle + overflow-safe gradient cap, phase bias pi/4,
variant `halfAngFastGC`). Experiment `cwl_N2_target-domain_DeepRNN_phase-lstm__halfAngFastGC`:
CWL 2-class DeepRNN target, Fp1-Fz, our threefry source nets, tuned CWL C2 phase-aware options
(20 epochs, no shuffle), threefry, master seed 0: the same folds, nets and options as
`notrigFastGC`. MATLAB R2025b, GTX 1650. Queue jobs `hagc_check`, `hagc_F1`, `hagc_diag`, `hagc_F10`.

## Check against the autodiff original (`checkHalfAngFastGC`)

Y, states and gradients within 1.3e-12 of `phaseAwareLSTM_halfAng` (6 Nov 2025), double, CPU and
GPU, including weights x30 (the +-20 clip hit); finite differences within 2e-7; cap 1.25 with
cosine 1; state carried (d sum(Y_T)/dX_1 equal in both, rel 2.7e-12, non-zero); 0.54 s against
12.4 s per forward+backward at H 30, B 161, T 500 (23x).

## Test accuracy (%)

| fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | mean (SD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| halfAngFastGC | 63.34 | 62.33 | 61.58 | 61.58 | 59.56 | 61.49 | 61.74 | 57.38 | 63.93 | 61.33 | 61.43 (1.85) |
| notrigFastGC | 64.43 | 62.84 | 59.65 | 63.00 | 61.16 | 63.17 | 63.09 | 61.74 | 62.00 | 59.65 | 62.07 (1.56) |

About 5.5 min per fold.

## Does the phase layer learn?

Moves, yes: `halfAngGCProbe` on every fold net: b1 moved 0.41-0.55 and the used b2 rows
0.08-0.11 (L2) from their exact init, U and Q lost orthonormal columns (drift 1.5-2.0, 2.2-2.5),
unused b2 rows exactly at init in all 10 folds.

Learns, not shown: pre-cap gradient norms on fold 1 were 1e20-1e28 (every call capped).
`diagHalfAngTrain` (synthetic two-class pi/2 phase shift, T 500, same options and head):

| layer in the slot | held-out acc | largest pre-cap grad norm |
|---|---|---|
| MATLAB lstmLayer(30) | 88.2% | - |
| halfAngFastGC, bias pi/4 | 47.5% | 1.3e17 |
| halfAngFastGC, bias 0 | 54.0% | 1.7e23 |
| halfAngFastGC, bias pi/2 | 50.6% | 3.6e7 |
| notrigFastGC | 50.6% | 9.8e9 |

Every phase-layer version stays at chance on a task a plain LSTM learns, so the 61-62% on CWL may
come mostly from the layers after the phase layer. Suspected cause: the gradient through the
fed-back phase atan2(Im c, Re c), whose derivative is 1/|c|, explodes over the recurrence.
