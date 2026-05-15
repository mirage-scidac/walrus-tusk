# Phase-Field Fracture Exemplar

As an example, we highlight phase-field fracture as a physics-specific workflow in walrus-tusk.
It provides source-data conversion, phase-field schema metadata, losses,
metrics, and visualization utilities on top of the generic `walrus_tusk.core`
training/rendering stack.

Prepare phase-field source data:

```bash
python -m walrus_tusk.phase_field.cli.prepare_data \
  --config examples/phase_field/prepare_data.yaml
```

Train using the generic fine-tuning CLI:

```bash
python -m walrus_tusk.cli.run_finetune \
  --config examples/phase_field/experiment_config.yaml
```

The phase-field converter owns the assumptions that are specific to fracture
data: HDF5 keys containing fracture times, the `damage` variable channel,
optional `history` derived from damage, material/loading encodings, and the
demo dataset registry.
