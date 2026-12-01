# Diabetes Status Classification using BRFSS 2015

## Project contents

- `Code/ML_Project.ipynb`: complete Google Colab/Jupyter notebook.
- `Code/Python_Files/notebook_code_cells.py`: companion Python source extracted from the notebook code cells.
- `Code/requirements.txt`: Python package requirements.
- `Report/ML_Project_Report.pdf`: report for reading and submission.
- `Report/ML_Project_Report.docx`: editable report copy.
- `Presentation/ML_Project_Presentation.pptx`: 15-slide presentation.
- `Dataset/`: dataset CSV, original dataset archive when available, and dataset information.
- `Figures/`: exported figures from the executed notebook.
- `Results/`: model comparison and result files, where available.
- `Links.txt`: dataset source links and presentation link status.

## How to run

1. Open `Code/ML_Project.ipynb` in Google Colab or Jupyter.
2. Upload the original `Data Set.zip` when the notebook requests it.
3. Run the notebook cells in order.
4. If running locally, install the packages listed in `Code/requirements.txt`.
5. Review the report and presentation alongside the notebook outputs.


## Project Demonstration
[Watch Project Demo](https://youtu.be/FN-TBeJ_hQU)
[Watch Project Demo](https://drive.google.com/file/d/1O-1v_jn80-nEAaKhQL9L3Kj_uF_GTIPg/view?usp=drivesdk)

https://youtu.be/FN-TBeJ_hQU
## Dataset and project scope

The dataset contains 253,680 survey records and 21 input features plus the
`Diabetes_012` target. The three target categories are no diabetes,
prediabetes, and diabetes.

This is a cross-sectional classification exercise using self-reported 2015
BRFSS survey indicators. It does not forecast future diabetes onset and must
not be used as a clinical diagnosis.

## Reproducibility and interpretation

The notebook uses a stratified 70/30 train/test split and training-only
scaling. It compares a majority-class baseline with multiple classifiers,
including tuned models and class-imbalance experiments. See the report for
metrics, limitations, and interpretation.

The report notes that the test partition was consulted during iterative model
comparison. It should therefore not be described as a completely untouched
final holdout. A new independent holdout or nested cross-validation is a
recommended improvement.

## Before submission

- Add your actual group number and student details to the report cover.
- Upload the presentation/video to Google Drive and add its shareable URL to
  `Links.txt`.
- Run the notebook in your own environment and confirm all cells execute.
- Confirm the report, code, and presentation follow your instructor's rules.
- Read and understand the work so you can explain it during the viva.
