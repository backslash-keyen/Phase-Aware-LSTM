**Table 3.** Baseline target domain classification performance (accuracy in %) for no-transfer and transfer under channel selection scheme. [variant: dualSourceTransfer]

| Network | CWL Validation | CWL Test | MI-2 Validation | MI-2 Test |
| --- | --- | --- | --- | --- |
| **No Transfer Learning** | | | | |
| DeepRNN | 58.15 (1.25) | 54.78 (1.13) |  |  |
| EEGNet | 64.66 (2.16) | 61.25 (1.32) |  |  |
| Transformer |  |  |  |  |
| **Transfer Learning with Common Channel Selection: Fp1–Fz \| C3–C4** | | | | |
| DeepRNN | 62.65 (4.16) | 57.72 (3.68) |  |  |
| EEGNet | 64.38 (1.81) | 61.05 (1.29) |  |  |
| Transformer |  |  |  |  |
| **Transfer Learning with Common Channel Selection: F3–F7** | | | | |
| DeepRNN |  |  | — | — |
| EEGNet |  |  | — | — |
| Transformer |  |  | — | — |

- experiment has not been run yet
- perfold_dataset.m has a single dualchannelsource/ folder, so an F3-F7 channel-selection source model cannot be addressed