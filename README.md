# Cancer Type Prediction from DNA Microarray Data

Classifies leukaemia patients as **ALL** (acute lymphoblastic) or **AML** (acute myeloid) from
7,129 gene expression values. It compares a Gaussian Process classifier with SVM and Random Forest
baselines and serves the trained models through a FastAPI endpoint.

The project began as a notebook and was restructured into a pipeline: ingest, preprocess, train,
evaluate, predict.

## Results

Accuracy on the held-out independent set (34 patients, 14 AML), with the final hyperparameters in
`src/evaluate.py`:

| Model | Test accuracy |
|---|---|
| **Gaussian Process** (DotProduct kernel) | **82.4%** (28/34) |
| SVM (sigmoid kernel, C=1, gamma=0.1) | 64.7% (22/34) |
| Random Forest (200 trees, max depth 20) | 58.8% (20/34) |

Rerun with `python run.py`. The Gaussian Process figure was identical across repeated runs.

With only 38 training and 34 test patients, a single misclassified patient moves accuracy by about
3 points, so treat these figures as indicative rather than precise.

## Data

The Golub et al. (1999) leukaemia dataset, included in `data/raw/`:

| File | Contents |
|---|---|
| `data_set_ALL_AML_train.csv` | 38 training patients × 7,129 genes |
| `data_set_ALL_AML_independent.csv` | 34 independent test patients |
| `actual.csv` | ALL / AML label per patient (47 ALL, 25 AML overall) |

## How it works

1. **Ingest** (`src/ingest.py`): loads the three CSV files.
2. **Preprocess** (`src/preprocess.py`):
   - drops the per-gene "call" columns and transposes the data to patients × genes;
   - label-encodes ALL/AML;
   - standardises each gene with `StandardScaler`;
   - reduces 7,129 genes to 32 components with PCA, keeping 95% of the variance.

   The scaler and PCA are fitted on the training set only, then saved for inference.
3. **Train** (`src/train.py`): tunes each model with grid search and with Bayesian optimisation
   (`scikit-optimize` `BayesSearchCV`), both using 5-fold cross-validation:
   - Gaussian Process: RBF, Matérn and DotProduct kernels;
   - SVM: RBF and sigmoid kernels;
   - Random Forest: depth, tree count and feature sampling.
4. **Evaluate** (`src/evaluate.py`): fits the chosen configurations and scores them on the
   independent set.
5. **Serve** (`api/main.py`): a FastAPI app that loads the saved scaler, PCA and model and returns
   a prediction with class probabilities.

## Quick start

```bash
pip install -r requirements.txt
python run.py                      # train, evaluate and save models to data/processed/
uvicorn api.main:app --reload      # start the API on http://127.0.0.1:8000
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/predict` | Classify one patient |

```json
POST /predict
{
  "features": [/* 7,129 raw gene expression values */],
  "model_name": "gaussian"
}
```

`model_name` is `gaussian`, `svm` or `rf`. The response contains `prediction` (0 or 1), `label`
(`ALL` or `AML`) and `probabilities` (empty for the SVM, which is trained without probability
estimates).

## Project structure

```
api/main.py          FastAPI inference service
src/ingest.py        load the raw CSV files
src/preprocess.py    clean, scale and apply PCA (saves scaler.pkl, pca.pkl)
src/train.py         grid search and Bayesian optimisation for each model
src/evaluate.py      final models and test-set scores
src/predict.py       load saved artefacts and predict
run.py               runs the full pipeline
data/raw/            dataset
data/processed/      saved scaler, PCA and models
```

## Tech stack

Python, scikit-learn, scikit-optimize, pandas, NumPy, joblib, FastAPI, Pydantic.
