# Table 3: no transfer and transfer with common channel selection

Table 3 of the paper compares no transfer with transfer under common channel selection, for
DeepRNN, EEGNet and Transformer, on CWL (Fp1–Fz and F3–F7) and MI. This folder rebuilds that
table from the seeded runs with the repository's own table builder. Nothing here is typed by hand,
and the paper's numbers are not stored.

```matlab
addpath replication; addpath replication/table3
buildTable3()        % both source-net branches; reads results only, trains nothing
```

Outputs, all generated:

| File | Content |
|---|---|
| `results/ours/table3.{md,csv,tex}` | Table 3 from target runs on our threefry source nets |
| `results/hpc/table3.{md,csv,tex}` | Table 3 from target runs on the authors' HPC source nets |
| `results/<branch>/table3_stats.csv` | one-tailed paired t-tests over folds (transfer vs no transfer) |
| `results/<branch>/manifest_merged.csv`, `fold_metrics.csv` | provenance: every manifest row used, and every fold |
| `results/table3_branches.md` | test accuracy of both branches side by side, with the reason for each blank |

## How the cells are filled

`buildTable3` calls `buildTables('tables', {'table3'}, 'variant', 'dualSourceTransfer', 'manifest', …, 'outDir', …)`
once per branch. The runs sit in separate scratch copies of the repository (run trees), so the
builder now takes several manifests (`'manifest', {…}`). It merges them (`private/mergeManifests.m`;
for an id done in two trees the later tree wins) and reads the saved per-fold evaluations as usual.
`runTrees.csv` lists, per branch, each tree's manifest (`kind = manifest`) and what it holds. The
DeepRNN no-transfer runs were written by `sourceReplication/runTargetBranch.m`, which keeps no
manifest row, so those two `cval_*.mat` files are listed directly (`kind = result`, with their
experiment id) and turned into one manifest row each. Edit the file if the trees move.

| Row | Experiment | Notes |
|---|---|---|
| No transfer | `cwl_N2_target-domain_<net>_<net>` | Loads no source net, so one run serves both branches. |
| Channel selection, Fp1–Fz | `cwl_N2_target-domain_<net>_basetransfer__dualSourceTransfer` | Fine-tunes the dual-channel (Fp1–Fz) source net on the target folds. Needs `cwl_N2_source-domain-2_<net>_<net>__dualSourceTransfer` (ours) or the extracted HPC dual-channel nets (hpc). |
| Channel selection, F3–F7 | none | Blank: `perfold_dataset.m` has one `dualchannelsource/` folder, so there is no F3–F7 dual-channel source. No run is queued. |
| MI columns | `mi_N2_target-domain_…` | Blank: MI runs are on hold. |

### Why channel selection uses `dualSourceTransfer`

The released `define_layerArchitecture.m` has no builder for layer `baseTransfer`, and the released
runner cannot train the dual-channel source (`source-domain-2`), so under the released code these
cells are `unsupported`. In the HPC result files the `baseTransfer` run trains nets that are
bit-identical to the no-transfer nets: the dual-channel source nets are loaded but never used
(`replication/sourceReplication/README.md`, section 4). A faithful rerun of the paper's row
therefore reproduces no transfer. The variant `dualSourceTransfer` makes it a real transfer, and that
is what these tables report. Its runs are labelled `__dualSourceTransfer` and kept apart from the
released-code runs.

### Not run yet

Cells whose runs have not finished stay blank, with `not-run` in the footnotes. They fill in when
`buildTable3()` is run again after the runs finish:

- Transformer no transfer (`tr_nt_F10`), channel selection on HPC nets (`tr_hpc_bt_F10`) and on our
  nets (`tr_ours_bt_F10`) are queued. The ours fold-1 gate `tr_ours_bt_F1` failed on its first
  build (`Invalid network.`), and the table says so until it is rerun.
- Transformer and EEGNet channel selection F3–F7, and every DeepRNN F3–F7 channel-selection cell:
  no run exists (see the table above).
- MI: held.

### SD

Cells are `mean (SD)` over the 10 folds, with the sample SD (MATLAB `std`, n−1), as in every other
table built here.
