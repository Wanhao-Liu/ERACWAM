# ERACWAM Deployment

This directory contains the real-machine deployment entry points for the two
ERCP checkpoints used in the 2026-05-27 experiment handoff.

## Files tracked in Git

- `run_realtime.py`: real-time two-camera inference and serial motor control.
- `merge_lora_export.py`: exports a LoRA checkpoint into a single deployment checkpoint.
- `README.md`: this deployment handoff and artifact manifest.

The merged checkpoint files are not tracked by Git because each file is about
12 GB. Keep them in artifact storage and verify them with the SHA256 values
below before running real-machine experiments.

## Deployment Checkpoints

Expected local paths after export:

| Model | Local path | Size bytes | SHA256 |
| --- | --- | ---: | --- |
| Factored action | `deployment/merged_factored_step020000.pt` | 12042053281 | `efabd51919243475c0f97a3d2711b034066a843134f9047b3e20942d3b2dd5fd` |
| Baseline | `deployment/merged_baseline_step020000.pt` | 12042054915 | `2388ae3aad9977c453843830189d49b2c87464e4d14ddbdc3db472591dcee439` |

Source LoRA checkpoints:

- `runs/ercp_idm_2cam224_1e-4_lora_qq_rpm/2026-05-25_15-51-42/checkpoints/weights/step_020000_lora.pt`
- `runs/ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline/2026-05-26_05-06-39/checkpoints/weights/step_020000_lora.pt`

Regenerate the merged deployment checkpoints:

```bash
source .venv-fastwam/bin/activate

python deployment/merge_lora_export.py \
  --checkpoint runs/ercp_idm_2cam224_1e-4_lora_qq_rpm/2026-05-25_15-51-42/checkpoints/weights/step_020000_lora.pt \
  --task ercp_idm_2cam224_1e-4_lora_qq_rpm \
  --output deployment/merged_factored_step020000.pt

python deployment/merge_lora_export.py \
  --checkpoint runs/ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline/2026-05-26_05-06-39/checkpoints/weights/step_020000_lora.pt \
  --task ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline \
  --output deployment/merged_baseline_step020000.pt
```

Verify local artifacts:

```bash
sha256sum deployment/merged_factored_step020000.pt deployment/merged_baseline_step020000.pt
```

## Real-Machine Run Commands

Factored action model:

```bash
python deployment/run_realtime.py \
  --checkpoint deployment/merged_factored_step020000.pt \
  --task ercp_idm_2cam224_1e-4_lora_qq_rpm \
  --camera_ids 0 2 \
  --serial_port COM4
```

Baseline model:

```bash
python deployment/run_realtime.py \
  --checkpoint deployment/merged_baseline_step020000.pt \
  --task ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline \
  --camera_ids 0 2 \
  --serial_port COM4
```

Use `--dry_run` first on the real deployment machine to validate model loading,
camera capture, preprocessing, and inference without sending serial commands.

## Runtime Notes

- Install project dependencies from `pyproject.toml`; deployment additionally
  requires `opencv-python` for cameras and `pyserial` for motor control.
- The script expects two camera views and concatenates them horizontally into a
  `[3, 224, 448]` tensor, matching training.
- The merged checkpoints embed `dataset_stats` and task metadata. Keep the
  `--task` value matched to the checkpoint; `run_realtime.py` validates this at
  startup.
