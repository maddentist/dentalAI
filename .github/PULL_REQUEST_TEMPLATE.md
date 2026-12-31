## Summary
<!-- Describe what this PR changes and why. -->

Fixes #<!-- optional issue number -->

## Type of Change
- [ ] Bug fix
- [ ] Model / training / preprocessing enhancement
- [ ] ONNX export or Kaggle/CI automation update
- [ ] Documentation / tests

## Validation Metrics (if model/training changed)
| Model | Metric (`mAP50` / Macro F1) | Before | After | Export Size (MB) |
| :--- | :--- | :---: | :---: | :---: |
| `teeth_fdi_seg.onnx` | mAP50 | — | — | — |
| `disease_crop_cls.onnx` | mAP50 / Macro F1 | — | — | — |
| `disease_seg.onnx` | mAP50 | — | — | — |

## Verification & Quality Checklist
- [ ] `python -m unittest discover -s tests -v` passes with 0 failures.
- [ ] Backwards-compatible for **both local execution and Kaggle notebooks** (existing `DentalDualTrainer` signatures and `/tmp` paths preserved).
- [ ] Anatomical & inference contracts preserved (`fliplr=0.0` for FDI, canonical `FDI_CLASSES` / `DISEASE_CLASSES` order, static ONNX `dynamic=False`, zero val/test leakage).
- [ ] Full Python docstrings (`Args` / `Returns`) or PowerShell comment-based help and step-by-step inline comments added for all new/modified code.
- [ ] `README.md` and `NOTICE` updated if pipeline stages, secrets, or dependencies changed.
- [ ] Confirmed **no secrets (`kaggle.json`, tokens), `.pt` checkpoints, raw datasets, or identifiable patient radiographs** are staged.
