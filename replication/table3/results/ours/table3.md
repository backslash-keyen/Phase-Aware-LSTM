**Table 3.** Baseline target domain classification performance (accuracy in %) for no-transfer and transfer under channel selection scheme. [variant: dualSourceTransfer]

| Network | CWL Validation | CWL Test | MI-2 Validation | MI-2 Test |
| --- | --- | --- | --- | --- |
| **No Transfer Learning** | | | | |
| DeepRNN | 58.15 (1.25) | 54.78 (1.13) |  |  |
| EEGNet | 64.66 (2.16) | 61.25 (1.32) |  |  |
| Transformer |  |  |  |  |
| **Transfer Learning with Common Channel Selection: Fp1–Fz \| C3–C4** | | | | |
| DeepRNN | 59.82 (3.34) | 55.63 (2.77) |  |  |
| EEGNet | 64.61 (2.26) | 61.52 (1.19) |  |  |
| Transformer |  |  |  |  |
| **Transfer Learning with Common Channel Selection: F3–F7** | | | | |
| DeepRNN |  |  | — | — |
| EEGNet |  |  | — | — |
| Transformer |  |  | — | — |

- experiment has not been run yet
- Invalid network.
- perfold_dataset.m has a single dualchannelsource/ folder, so an F3-F7 channel-selection source model cannot be addressed