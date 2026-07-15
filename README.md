# Code Release

This folder contains code for reproducing the final analyses described in the manuscript. Patient-level data, model checkpoints, trained model objects, generated figures, and result tables are not included.

## Contents

- `notebooks/model_final.ipynb`: final six-feature TabPFN model workflow.
- `scripts/model_utils.py`: shared model training and evaluation utilities.
- `scripts/reviewer_calibration_analysis.py`: calibration curve, Brier score, calibration intercept, and calibration slope.
- `scripts/reviewer_dca_analysis.py`: decision curve analysis.
- `scripts/survival_cox_ph_assumption.py`: Cox model summary, C-index, and Schoenfeld residual-based proportional hazards assessment.
- `scripts/survival_cox_ph_sensitivity.py`: optional sensitivity checks for dichotomized or stratified Cox variants.
- `requirements.txt`: Python package requirements.

## Data Availability

No patient-level data are included in this public code folder. To run the code, place de-identified local files under `data/` using the file names described in `data/README.md`.

The repository is configured to ignore common data and output formats, including `.xlsx`, `.csv`, `.joblib`, `.ckpt`, `.RData`, generated `results/`, generated `figures/`, and generated `output/` folders.

## Basic Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the final model notebook:

```bash
jupyter notebook notebooks/model_final.ipynb
```

After the notebook generates `results/tabpfn_validation_predictions.csv` locally, the calibration and DCA scripts can be run:

```bash
python scripts/reviewer_calibration_analysis.py
python scripts/reviewer_dca_analysis.py
```

The survival-model scripts require the survival-analysis files described in `data/README.md`:

```bash
python scripts/survival_cox_ph_assumption.py
python scripts/survival_cox_ph_sensitivity.py
```

