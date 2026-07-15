# Data Placeholder

Patient-level data are not included in this release folder.

Expected local files for the final classification model:

- `处理后数据.xlsx`: processed predictor table, one row per patient.
- `金标准数据.xlsx`: binary reference label table containing column `CSF金标准`.
- Optional TabPFN checkpoint file if running the local checkpoint version used by the notebook.

Expected local files for the Cox proportional hazards script:

- `处理后数据.xlsx`
- `金标准数据.xlsx`
- `Event.xlsx`, containing `Ending Event` and `OS(month)`.

Expected local file for Cox sensitivity checks:

- `survival_model_data.xlsx`, containing numeric columns `KPS`, `Na`, `Cl`, `time`, and `status`.

These files should remain local and should not be committed to the public repository.

