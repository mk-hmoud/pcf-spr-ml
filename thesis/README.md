# Thesis — Machine Learning for the Design of PCF-SPR Sensors

LaTeX source for the PhD thesis. Generic skeleton; swap into the official EUL
template when available (chapter prose is template-independent).

## Build
```
cd thesis
pdflatex main
biber main
pdflatex main
pdflatex main
```
Output: `main.pdf`.

## Layout
- `main.tex` — document class, packages, title page, front matter, chapter includes.
- `references.bib` — bibliography (BibLaTeX + biber). Entries marked `TODO` need verifying.
- `chapters/` — one file per chapter. Status is noted at the top of each file:
  - **READY** (drafting now): `00_introduction` (drafted), `01_background`,
    `02_model_validation`, `03_dataset_generation`.
  - **PARTIAL**: `05_surrogate` (forward head final; sensitivity in flux).
  - **PENDING**: `04_dataset`, `06_inverse_design`, `07_discussion`, `08_conclusions`.

## Source material (what each chapter draws from)
- Background/lit review → `corpus/out/` (116 included studies), `docs/literature-review.md`.
- Model/validation → `model/tier1*.py`, `analysis/validation/`, `docs/device-validation-li.md`.
- Dataset generation → `pipelines/`, `analysis/scout_sweep.py`, `docs/dataset-design.md`,
  `docs/lambda-window-scope.md`.
- Surrogate → `analysis/surrogate/`, `runs/`, `docs/sensitivity-label-lambda-window.md`.
