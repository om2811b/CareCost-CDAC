"""
Reusable preprocessing pipelines for CareCost.

Supports regression and classification models,
optional numerical scaling, and feature engineering.
"""

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.features import create_features


# -----------------------------------------
# 1. Original numerical features
# -----------------------------------------

NUMERICAL_FEATURES = [
    "age",
    "bmi",
    "children",
    "city_tier",
    "exercise_days_wk",
    "chronic_conditions",
    "deductible_inr",
    "prior_claims",
    "income_lakh"
]


# -----------------------------------------
# 2. Original categorical features
# -----------------------------------------

CATEGORICAL_FEATURES = [
    "sex",
    "smoker",
    "region",
    "occupation",
    "alcohol",
    "policy_type"
]


# -----------------------------------------
# 3. Engineered features
# -----------------------------------------

BINARY_FEATURES = [
    "is_obese",
    "smoker_x_obese",
    "bmi_missing"
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "age_group",
    "bmi_category"
]

RAW_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)


# -----------------------------------------
# 4. Build ColumnTransformer
# -----------------------------------------

def build_preprocessor(
    scale_numeric=True,
    use_engineered_features=True
):
    """
    Create an unfitted ColumnTransformer.

    Parameters
    ----------
    scale_numeric : bool
        Apply StandardScaler to numerical features.

    use_engineered_features : bool
        Include engineered features in preprocessing.

    Returns
    -------
    ColumnTransformer
    """

    numerical_features = NUMERICAL_FEATURES.copy()

    categorical_features = CATEGORICAL_FEATURES.copy()

    if use_engineered_features:
        categorical_features += (
            ENGINEERED_CATEGORICAL_FEATURES
        )

    # Numerical preprocessing

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
                if scale_numeric
                else "passthrough"
            )
        ]
    )

    # Binary preprocessing

    binary_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            )
        ]
    )

    # Categorical preprocessing

    categorical_pipeline = Pipeline(
        steps=[
            (
                "convert_object",
                FunctionTransformer(
                    pd.DataFrame.astype,
                    kw_args={"dtype": object},
                    feature_names_out="one-to-one"
                )
            ),
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    # Combine transformations

    transformers = [
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        )
    ]

    if use_engineered_features:

        transformers.append(
            (
                "binary",
                binary_pipeline,
                BINARY_FEATURES.copy()
            )
        )

    transformers.append(
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# -----------------------------------------
# 5. Complete preprocessing pipeline
# -----------------------------------------

def build_preprocessing_pipeline(
    scale_numeric=True,
    use_engineered_features=True
):
    """
    Create an unfitted preprocessing pipeline
    accepting original customer features.
    """

    steps = []

    if use_engineered_features:

        steps.append(
            (
                "feature_engineering",
                FunctionTransformer(
                    func=create_features,
                    validate=False
                )
            )
        )

    steps.append(
        (
            "preprocessing",
            build_preprocessor(
                scale_numeric=scale_numeric,
                use_engineered_features=(
                    use_engineered_features
                )
            )
        )
    )

    return Pipeline(steps=steps)


# -----------------------------------------
# 6. Complete model pipeline
# -----------------------------------------

def build_model_pipeline(
    estimator,
    scale_numeric=True,
    use_engineered_features=True
):
    """
    Combine preprocessing with a machine
    learning estimator.

    Supports both regression and classification.
    """

    preprocessing = build_preprocessing_pipeline(
        scale_numeric=scale_numeric,
        use_engineered_features=(
            use_engineered_features
        )
    )

    steps = list(preprocessing.steps)

    steps.append(
        ("model", estimator)
    )

    return Pipeline(steps=steps)