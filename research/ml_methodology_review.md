# Independent ML methodology inspection

Date: 2026-12-14. Scope: read-only inspection of the implementation before final test evaluation. No training files, manifest, hyperparameters or weights were changed by this review. This is a source-code review, not a claim to have reproduced the training run.

Inspected: `src/corefracture/data.py`, `experiment.py`, `metrics.py`, `models.py`; `scripts/evaluate.py`, `download_data.py`; `configs/experiment.json`.

## Findings

No critical mask-conversion, split-leakage or foreground-metric implementation issue was found in the inspected version.

The dataset download script verifies the archive and source hashes, keeps the locked manifest and reconstructs binary masks from decoded RGB red/yellow colors. It does not assume stable PNG palette indices. The loader resizes RGB with bilinear interpolation and binary masks with nearest-neighbor interpolation. Geometry augmentations are shared between each image and mask; brightness is applied only to images.

Training constructs train/validation datasets only. Foreground weight uses training masks only. Test file existence/hash inspection in manifest validation does not use test labels for fitting or model choice. Both model experiments reset the epoch augmentation seed and use a separately seeded data-order generator.

Checkpoint selection maximizes validation foreground micro Dice at sigmoid threshold 0.5, with validation loss as the tie-break. The evaluation script chooses the final model from validation training records and writes the selection record before evaluating test labels. It verifies that the training configuration and manifest hash match the evaluation inputs.

Foreground micro Dice and IoU are computed from summed TP/FP/FN counts. Per-image macro metrics have an explicit convention of 1 for an empty truth and empty prediction. Test results additionally report positive-image macro scores and false positives on empty images; these should be retained because 33 of 53 test images have no fracture target. The all-background accuracy baseline helps prevent misreading pixel accuracy.

ONNX parity uses validation samples. Test example selection is intentionally illustrative (worst/median/best positives plus two empty-mask cases) and does not feed back into model selection.

## Limits that must remain visible

- One random seed and 32 epochs describe one controlled experiment; they do not establish universal architecture superiority or convergence.
- Bootstrap intervals resample inferred overlapping-view groups. Missing original well/core IDs prevent a well-independent uncertainty claim.
- Five reserved `new` images were selected before training from positive singleton groups in the same corpus. They are excluded from train/validation/test, but are not external validation or a representative estimate of fracture prevalence.
- Metrics refer to 256×256 masks at fixed threshold 0.5. Downsampling may alter narrow boundaries, and there is no physical scale calibration.
- Published Figure 6 crops in the public web gallery demonstrate inference functionality only; their membership in the training corpus is unknown. They are distinct in purpose from the five private reserved examples.
- These are compact adaptations of U-Net/residual/attention ideas, trained from scratch, not reproductions of MFAPNet or the architecture papers.

Frozen manifest hash checked during research handoff:
`aa314f209f2fe7ac61f6745be477a6fd798fef6bcdc544ecb675649bf2507432`.

