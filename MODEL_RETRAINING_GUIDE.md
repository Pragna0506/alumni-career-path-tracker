# Fixing model loading and prediction in Streamlit Cloud

## Why the old app failed

The previous model pickle files were created with a different scikit-learn environment from the one used by the deployed app. The `Tree.__cinit__` error occurs while `joblib.load()` is deserializing a scikit-learn tree model. The old prediction page also added missing columns as zero and reused one input DataFrame for models trained with different feature sets.

The replacement code in this project fixes the model feature definitions and trains preprocessing together with each model in a scikit-learn Pipeline.

## Step 1 — Keep the datasets in the project

Check that these files exist:

- `data3/education_career_success.csv`
- `data3/job_placement.csv`

## Step 2 — Install the pinned packages

Use Python with a version supported by the package wheels and install the packages in `requirements.txt`:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The important serialization versions are `scikit-learn==1.8.0`, `joblib==1.5.3`, and `numpy==2.3.5`. Keep the scikit-learn version identical in the training and Streamlit Cloud environments.

## Step 3 — Retrain the four models

Open a terminal in the repository root (the same folder that contains `app.py`) and run:

```bash
python train_models.py
```

The script trains:

- `salary_model.pkl` — predicts `Starting_Salary` from education/career profile features.
- `promotion_model.pkl` — predicts `Years_to_Promotion` without using that target as an input.
- `satisfaction_model.pkl` — predicts `Career_Satisfaction` without using that target as an input.
- `placement_model.pkl` — predicts `placement_status` from the separate `job_placement.csv` dataset.

Each model includes its own imputation and categorical encoding pipeline. Do not manually add zero-valued columns or reuse one model's feature list for another model.

## Step 4 — Check the generated files

After training, confirm that `models/` contains the four newly generated `.pkl` files and `model_metrics.json`. The script prints test-set metrics and the scikit-learn version used for training.

## Step 5 — Push the updated project to GitHub

Commit and push these files:

- `pages/6_Predictions.py`
- `train_models.py`
- `requirements.txt`
- all four newly generated model `.pkl` files in `models/`
- `models/model_metrics.json`

Do not push the old pickle files over the new ones. The new files must replace them in the repository.

## Step 6 — Redeploy Streamlit Cloud

Open the app in Streamlit Community Cloud, select **Manage app**, and reboot the app after GitHub has the new files. If dependency installation is required, wait for the rebuild to finish. Then open **Career Prediction Center** and test the career prediction form and placement prediction form separately.

## Important notes

- Do not change only the scikit-learn version while keeping the old `.pkl` files. Retrain and replace the model files.
- The salary values are displayed in the same units as the source dataset; the dataset does not define a currency symbol.
- Model scores depend on the supplied datasets and the held-out split. They are not guarantees of real-world performance.
- Career readiness is a rule-based dashboard score, not a fifth trained model.
