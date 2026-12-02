# notrigFastGC, 10 folds (2026-11-29)

Named version `notrigFastGC` (fast notrig + overflow-safe gradient cap, variant `notrigFastGC`).
Experiment `cwl_N2_target-domain_DeepRNN_phase-lstm__notrigFastGC`: CWL 2-class DeepRNN target,
Fp1-Fz, our threefry source nets, tuned CWL C2 phase-aware options (20 epochs, no shuffle),
threefry, master seed 0. MATLAB R2025b, GTX 1650. Queue jobs `nfgc_check`, `nfgc_F1`, `nfgc_F10`.

## Check against the autodiff original (`checkNotrigFastGC`)

Y within 3e-13, states 1e-13, gradients 3e-12 (double, CPU and GPU); finite differences within
6e-7; every learnable gradient capped to 1.25 with the direction kept; one forward+backward at
H 30, B 161, T 500 on the GPU 0.45 s against 9.9 s for the original (22x).

## Test accuracy (%)

| fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | mean (SD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 64.43 | 62.84 | 59.65 | 63.00 | 61.16 | 63.17 | 63.09 | 61.74 | 62.00 | 59.65 | 62.07 (1.56) |

About 5.5 min per fold (54 min for folds 2-10).

## The phase layer trains

`nfgcProbe` on every saved net: b1 moved 0.38-0.54 and the used rows of b2 0.09-0.15 (L2) from
their exact 0/1 init; U and Q lost their orthonormal columns (drift 1.5-2.0 and 2.2-2.6); the
unused b2 rows (zero gradient by construction) stay exactly at init in all 10 folds.

Earlier phase-aware numbers were trained with the layer frozen by the gradient overflow, so they
are not comparable; other versions need a rerun with the cap before a benchmark.
