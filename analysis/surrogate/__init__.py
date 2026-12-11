"""Forward surrogate for the Tier-1 PCF-SPR solve (Step 2 of the thesis plan).

Replaces a COMSOL mode analysis with a fast regressor mapping
``(p, dr, tau, na, lambda) -> complex modal n_eff`` for the continuity-tracked
("selected") mode branch produced by ``analysis/mode_tracker.py``. Confinement
loss and every downstream quantity (resonance wavelength, wavelength
sensitivity) are derived analytically from the predicted ``n_eff`` -- never
stored as labels, matching the dataset contract in ``docs/dataset-design.md``.

Design requirements, from ``docs/caae-to-spr-analysis.md`` (load-bearing for all
three generative routes):

* **spectrum-level, not scalar** -- predict ``n_eff`` at every wavelength so the
  full confinement-loss spectrum, its resonance peak and the sensitivity can be
  reconstructed by querying the surrogate over a wavelength grid;
* **evaluated on geometries never seen in training** -- all splits are grouped by
  ``geometry_group`` (see :func:`dataset.grouped_split`);
* **uncertainty-aware** (target) -- the model family chosen for the production
  surrogate should report predictive uncertainty so the inverse designer can
  distrust it where it is weak.

Accuracy bar to beat (PLOS One 2025, same device class): test R2 of 0.998 for
``n_eff``, 0.961 for confinement loss, 0.868 for sensitivity. The sensitivity
number is the hard one and is a finite difference across ``na`` (Obstacle 5), so
:mod:`analysis.surrogate.metrics` reports cross-``na`` error correlation, not only
pointwise R2.

Submodules
----------
dataset  : load adaptive-sweep spectra, assemble the pointwise (X, y) frame,
           geometry-grouped train/val/test splits.
metrics  : regression metrics on n_eff plus physics metrics (CL spectrum, resonance
           wavelength, sensitivity, cross-na error correlation).
baseline : zero-dependency reference models (standardized linear least squares,
           k-nearest-neighbours) that establish an honest error floor before any
           heavier (tree / GP / neural) model is introduced.
"""

from analysis.surrogate.dataset import (  # noqa: F401
    FEATURES,
    TARGETS,
    confinement_loss_db_per_m,
    build_pointwise,
    grouped_split,
    load_spectra,
)
