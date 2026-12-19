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

Currently under development.

- [x] Environment setup
- [x] Dependency installation
- [x] Project folder structure
- [ ] Exploratory data analysis
- [ ] Feature engineering
- [ ] Data preprocessing
- [ ] Model training
- [ ] Model evaluation
- [ ] Final predictions
- [ ] Streamlit application
- [ ] Final documentation

## Data Privacy

Raw datasets and trained model files are excluded from version control pending confirmation of competition sharing permissions.

## Disclaimer

This project is developed for educational and hackathon purposes. Predictions should not be treated as medical advice or used as the sole basis for insurance decisions.