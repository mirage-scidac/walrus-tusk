# Local Phase-Field Data

Place the downloaded Hugging Face archive for the steel horizontal-loading subset here so the conversion smoke test can run from a stable location.

Expected layout:

```text
data/260429_small/
  snapshot/
    PHASE-FIELD/
      steel/
        horizontal_bc/
          test_z_batch_000.tar.gz
  cache/
  cache_fake3d_128/
```

Recommended download command:

```bash
python data/download_real_archive.py --target_dir <directory name>
```

After the archive is present, run:

```bash
PYTHONPATH=src \
python -m walrus_tusk.phase_field.cli.prepare_data \
  --config data/<directory name>/prepare_data.yaml \
  --max-samples 1
```

For the fake-3D cache used by `experiments/260429/configs/phase_field_finetune_steel_horizontal.yaml`, run:

```bash
PYTHONPATH=src \
python -m walrus_tusk.phase_field.cli.prepare_data \
  --config data/260429_small/prepare_phase_field_data_fake3d_128.yaml
```
