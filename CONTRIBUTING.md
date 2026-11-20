# Contributing

For local development across dependent checkouts, prefer editable installs (`pip install -e`) for rapid iteration. When writing a new specialization package:

1. Create a separate repository or package that depends on `walrus-tusk`.
2. Provide example configs and a small demo dataset to validate the end-to-end workflow.
3. Add tests that exercise both the conversion and the rendered Walrus config produced by `walrus-tusk`.

## Design note

Keep domain-specific code (data converters, field schemas, derived loss/metric implementations, and example notebooks) in separate repositories or packages that depend on `walrus-tusk`. That separation keeps the adapter small and reusable across different research projects.

## Running tests

Run the core test suite for the adapter layer:

```bash
conda run -n walrus-tusk python -m pytest -q tests/core
```

For domain-specific tests (data conversion, metrics, visualizers), run the test suite provided by the specialization package that depends on `walrus-tusk`.
