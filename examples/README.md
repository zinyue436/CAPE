# Synthetic input examples

`questions.csv` and `slides.csv` demonstrate the batch runner's column names.
The slide path is intentionally nonexistent and the answer label is only a
format example. Use these files with `configs/default.yaml` (mock mode).
They are not clinical data, a benchmark, or evidence of model accuracy.

Real manifest rows need a `slide_id` matching the question's `Slide`, plus a
`path` (or `wsi_path`) readable on the machine running CAPE. Question `ID`
values must be unique. Provide options and a gold `Answer` label for close VQA.
