# CareCost-CDAC

## Healthcare Insurance Claim and Hospitalisation Risk Prediction

CareCost is an end-to-end machine learning project developed for the C-DAC Saarthi 360 Hackathon. The project aims to analyse healthcare insurance data and build predictive models for annual insurance claims and hospitalisation risk.

## Project Objectives

- Predict annual healthcare insurance claim amounts.
- Estimate the probability of hospitalisation.
- Identify important factors influencing healthcare costs.
- Compare multiple machine learning algorithms.
- Build an interactive prediction application using Streamlit.

## Dataset Overview

| Dataset | Records | Columns |
|---|---:|---:|
| Training dataset | 4,000 | 18 |
| Testing dataset | 1,500 | 16 |
| Sample submission | 1,500 | 3 |

### Target Variables

- `annual_claim_k`: Annual insurance claim amount in thousands of INR.
- `hospitalised`: Binary hospitalisation indicator.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Planned Machine Learning Models

### Regression

- Linear Regression
- Polynomial Regression
- Ridge Regression
- Lasso Regression
- Elastic Net
- Decision Tree
- Bagging
- Random Forest
- AdaBoost
- XGBoost
- Artificial Neural Network

### Classification

- Logistic Regression
- Decision Tree
- Bagging
- Random Forest
- AdaBoost
- XGBoost
- Artificial Neural Network

## Evaluation Metrics

**Regression:** RMSE, MAE and R² Score.

**Classification:** Accuracy, Precision, Recall, F1 Score and ROC-AUC.

## Project Structure

```text
CareCost-CDAC/
├── data/
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── reports/
│   └── figures/
├── submissions/
├── app.py
├── run_all.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```
## Project Status

The project is currently under active development.

### Completed

- [x] Python environment setup
- [x] Dependency installation
- [x] Git and GitHub configuration
- [x] Project folder structure
- [x] Dataset loading and validation
- [x] Exploratory data analysis
- [x] Feature engineering
- [x] Leak-free preprocessing pipelines
- [x] Baseline regression models
- [x] Baseline classification models
- [x] Five-fold cross-validation
- [x] Baseline model selection
- [x] Leaderboard scoring implementation
- [x] Baseline evaluation reports
- [x] Baseline notebook reproducibility
- [x] Polynomial Regression
- [x] Ridge, Lasso and Elastic Net
- [x] Hyperparameter tuning using GridSearchCV
- [x] Nested cross-validation
- [x] Coefficient and feature selection analysis
- [x] Advanced regression model comparison
- [x] Advanced regression reproducibility

### Upcoming

- [ ] Decision Trees
- [ ] Bagging and Random Forest
- [ ] AdaBoost and XGBoost
- [ ] Artificial Neural Networks
- [ ] Classification threshold optimisation
- [ ] Final model comparison and selection
- [ ] Final test predictions
- [ ] Streamlit prediction application
- [ ] Premium suggestion and smoking scenario
- [ ] Model card
- [ ] End-to-end reproduction script
- [ ] Final presentation and demonstration

## Baseline Machine Learning Models

The baseline modelling stage establishes reference
performance for annual insurance claim prediction
and hospitalisation risk classification.

### Experimental Setup

| Parameter | Configuration |
|---|---|
| Labelled records | 4,000 |
| Competition test records | 1,500 |
| Original input features | 15 |
| Engineered features | 5 |
| Processed features | 42 |
| Training records | 3,200 |
| Validation records | 800 |
| Training-validation split | 80:20 |
| Random state | 42 |
| Regression cross-validation | 5-fold KFold |
| Classification cross-validation | 5-fold StratifiedKFold |
| Regression experiments | 6 |
| Classification experiments | 5 |
| Cross-validation model fits | 55 |

### Regression Baselines

The regression target is `annual_claim_k`,
representing annual insurance claims in INR thousands.

| Model | MAE | RMSE | Holdout R² | CV R² Mean |
|---|---:|---:|---:|---:|
| Dummy Mean | 49.7131 | 86.9543 | -0.0001 | -0.0091 |
| Dummy Median | 44.2985 | 89.5700 | -0.0612 | -0.0643 |
| Linear Regression - Raw Features | 35.7475 | 67.9242 | 0.3897 | 0.3757 |
| Linear Regression | 29.1095 | 56.4210 | 0.5789 | 0.5277 |
| Linear Regression - Clipped | 28.6181 | 56.1409 | 0.5831 | 0.5321 |
| **Linear Regression - Log Target** | **20.8267** | **49.2462** | **0.6792** | **0.6759** |

The log-transformed target model achieved the
strongest regression baseline performance.

The target transformation uses `log1p`, followed
by `expm1` to return predictions to the original
claim scale.

![Regression Model Comparison](reports/figures/11_regression_model_comparison.png)

### Classification Baselines

The classification target is `hospitalised`.

Approximately 12% of the labelled members were
hospitalised during the observation period.

The following holdout metrics use a threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Most Frequent | 0.8800 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Dummy Prior | 0.8800 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Dummy Stratified | 0.7862 | 0.1359 | 0.1458 | 0.1407 | 0.5097 |
| **Logistic Regression** | **0.8800** | **0.5000** | 0.0521 | 0.0943 | **0.7432** |
| Balanced Logistic Regression | 0.7350 | 0.2478 | **0.5938** | **0.3497** | 0.7416 |

Standard Logistic Regression achieved the highest
mean cross-validation ROC-AUC among the baseline
classifiers.

Balanced Logistic Regression improved hospitalisation
recall at the default threshold, with an associated
increase in false positives.

![Classification ROC Curves](reports/figures/16_classification_roc_curves.png)

![Confusion Matrices](reports/figures/17_classification_confusion_matrices.png)

### Selected Baseline Models

| Task | Model | Holdout | Five-fold CV Mean ± Std |
|---|---|---:|---:|
| Regression (R²) | Linear Regression - Log Target | 0.6792 | 0.6759 ± 0.0829 |
| Classification (ROC-AUC) | Logistic Regression | 0.7432 | 0.7389 ± 0.0228 |

These models establish reference performance for
subsequent model families.

### Hackathon Scoring

The competition uses the following scoring formula.

```text
Gini = 2 × ROC-AUC − 1

Score = 50 × max(0, R²) + 50 × max(0, Gini)
```

| Evaluation | Score |
|---|---:|
| Hackathon baseline | 50.0000 |
| Hackathon target | 57.8000 |
| Local holdout score | 58.2812 |
| Combined CV mean estimate | 57.6862 |

The combined CV estimate uses the mean regression
and classification metrics from their respective
cross-validation strategies.

Official leaderboard results are calculated separately
using hidden competition test labels.

![Baseline Performance](reports/figures/18_baseline_leaderboard_comparison.png)

### Key Business Findings

- Feature engineering increased holdout R² from
  0.3897 to 0.5789 for Linear Regression.

- Log-target Linear Regression reduced holdout
  MAE to approximately ₹20,827.

- A majority-class classifier achieved 88% accuracy
  while missing every hospitalisation case.

- Balanced Logistic Regression detected 57 out of
  96 hospitalised members, compared with 5 detected
  by Standard Logistic Regression at threshold 0.50.

- High-value insurance claims remain challenging
  to predict accurately.

- Further threshold optimisation is required to
  balance hospitalisation detection and wellness
  outreach workload.

### Leakage Prevention and Limitations

- Member identifiers and target columns are excluded
  from the input features.

- Feature engineering and preprocessing are integrated
  into scikit-learn pipelines.

- Imputation, encoding and scaling are fitted within
  the corresponding training folds.

- Competition test labels are unavailable and are
  never manually assigned.

- Exploratory analysis preceded the holdout split
  and informed feature design. The holdout results
  are treated as internal validation estimates.

- Class-weighted scores require calibration assessment
  before interpretation as individual risk probabilities.

- Predictions are intended for academic evaluation.
  Real-world insurance or healthcare use would require
  additional validation, fairness assessment and review.

### Baseline Reproduction

Activate the project virtual environment and install
the dependencies listed in `requirements.txt`.

Place the competition-provided CSV files inside
the `data/` directory.

```text
data/
├── carecost_train.csv
├── carecost_test.csv
└── carecost_sample_submission.csv
```

Register the project kernel once.

```powershell
python -m ipykernel install --user --name carecost-cdac --display-name "Python (CareCost-CDAC)"
```

Run the following command from the project root
to reproduce the baseline notebook and its reports.

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=carecost-cdac --ExecutePreprocessor.timeout=600 notebooks/04_baseline_models.ipynb
```

### Baseline Documentation and Reports

| Resource | Link |
|---|---|
| Baseline notebook | [View notebook](notebooks/04_baseline_models.ipynb) |
| Feature engineering | [View module](src/features.py) |
| Preprocessing pipeline | [View module](src/preprocessing.py) |
| Evaluation functions | [View module](src/evaluate.py) |
| Regression comparison | [View CSV](reports/baseline/03_regression_comparison.csv) |
| Classification comparison | [View CSV](reports/baseline/06_classification_comparison.csv) |
| Combined model comparison | [View CSV](reports/baseline/11_baseline_model_comparison.csv) |
| Leaderboard comparison | [View CSV](reports/baseline/10_leaderboard_comparison.csv) |
| All baseline reports | [View reports](reports/baseline/) |
| Visualisations | [View figures](reports/figures/) |

### Upcoming Model Families

- Polynomial Regression
- Ridge Regression
- Lasso Regression
- Elastic Net
- Decision Trees
- Bagging
- Random Forest
- AdaBoost
- XGBoost
- Artificial Neural Networks

## Advanced Regression Models

This stage investigates nonlinear relationships, regularisation and automatic feature selection for annual insurance claim prediction.

### Models Implemented

- Polynomial Regression
- Ridge Regression (L2)
- Lasso Regression (L1)
- Elastic Net Regression (L1 + L2)

Each model was evaluated using both original
and log-transformed claim targets.

### Feature Transformation

| Feature Group | Original | Transformed |
|---|---:|---:|
| Numerical | 9 | 54 |
| Binary | 3 | 3 |
| One-hot encoded | 30 | 30 |
| Total processed features | 42 | 87 |

Degree-two polynomial expansion was applied to numerical features inside the preprocessing pipeline.

### Model Evaluation Strategy

- 80:20 training-validation split
- Five-fold cross-validation
- GridSearchCV hyperparameter optimisation
- Nested five-fold cross-validation for tuned models
- Fold-specific imputation, encoding and scaling
- Evaluation on the original claim scale

### Regression Performance

| Model | Holdout R² | CV R² Mean ± Std |
|---|---:|---:|
| Polynomial Log | 0.6733 | 0.6821 ± 0.0831 |
| Ridge Log | 0.6733 | 0.6817 ± 0.0834 |
| Lasso Log | 0.6745 | 0.6804 ± 0.0837 |
| Elastic Net Log | 0.6744 | 0.6797 ± 0.0829 |
| Linear Log | 0.6792 | 0.6759 ± 0.0829 |

![Regression CV Comparison](reports/figures/19_regression_cv_comparison.png)

### Impact of Target Transformation

Log-transformed targets consistently improved
cross-validation performance across the evaluated
regression families.

![Raw vs Log](reports/figures/20_raw_vs_log_performance.png)

### Feature Selection

| Model | Retained | Eliminated |
|---|---:|---:|
| Ridge Raw | 87 | 0 |
| Ridge Log | 87 | 0 |
| Lasso Raw | 53 | 34 |
| Lasso Log | 80 | 7 |
| Elastic Net Raw | 83 | 4 |
| Elastic Net Log | 80 | 7 |

![Feature Selection](reports/figures/23_feature_selection_comparison.png)

### Key Findings

- Polynomial Log achieved the highest mean CV R².
- Ridge reduced coefficient magnitude while retaining
  all processed features.
- Lasso Raw eliminated 39.08% of processed features.
- Elastic Net demonstrated combined regularisation
  and feature selection.
- Linear Log achieved the strongest holdout R².
- High-value claims remain difficult to predict.

### Selected Regression Candidate

Polynomial Regression with a log-transformed target was selected as the leading regression candidate.

| Metric | Value |
|---|---:|
| Holdout R² | 0.6733 |
| CV R² | 0.6821 |
| CV R² Standard Deviation | 0.0831 |
| CV RMSE | 49.3153 |
| CV MAE | 21.2650 |

MAE and RMSE are expressed in thousands of INR.

The improvement over Linear Log Regression was modest.
The simpler linear model remains a competitive alternative.

![Residual Analysis](reports/figures/24_polynomial_residual_analysis.png)

### Reproducibility

Run the following command from the project root after
completing the baseline reproduction steps.

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=carecost-cdac --ExecutePreprocessor.timeout=3600 notebooks/05_advanced_regression.ipynb
```

### Advanced Regression Resources

| Resource | Link |
|---|---|
| Notebook | [View notebook](notebooks/05_advanced_regression.ipynb) |
| Model comparison | [View CSV](reports/advanced_regression/01_regression_comparison.csv) |
| Model selection | [View CSV](reports/advanced_regression/02_regression_selection.csv) |
| Fold results | [View CSV](reports/advanced_regression/03_fold_results.csv) |
| Coefficients | [View CSV](reports/advanced_regression/04_coefficients.csv) |
| Feature selection | [View CSV](reports/advanced_regression/05_feature_selection.csv) |
| All reports | [View reports](reports/advanced_regression/) |

## Data Privacy

Raw datasets and trained model files are excluded from version control pending confirmation of competition sharing permissions.

## Disclaimer

This project is developed for educational and hackathon purposes. Predictions should not be treated as medical advice or used as the sole basis for insurance decisions.