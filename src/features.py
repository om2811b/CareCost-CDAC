
"""
CareCost Feature Engineering Module.

Create consistent features for training,
testing and inference.
"""

import numpy as np
import pandas as pd


ENGINEERED_FEATURES = [
    "age_group",
    "bmi_category",
    "is_obese",
    "smoker_x_obese",
    "bmi_missing"
]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create five engineered features from raw inputs.

    Parameters
    ----------
    df : pd.DataFrame
        Original input features.

    Returns
    -------
    pd.DataFrame
        Original and engineered features.
    """

    required_columns = ["age", "bmi", "smoker"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.copy()

    # 1. Age group
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, np.inf],
        labels=[
            "Under 25",
            "25-34",
            "35-44",
            "45-54",
            "55-64",
            "65+"
        ],
        right=False
    )

    # 2. BMI category
    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25, 30, np.inf],
        labels=[
            "Underweight",
            "Normal",
            "Overweight",
            "Obese"
        ],
        right=False
    )

    # 3. Obesity indicator
    df["is_obese"] = np.where(
        df["bmi"].isna(),
        np.nan,
        (df["bmi"] >= 30).astype(int)
    )

    # 4. Smoking-obesity interaction
    smoker_flag = df["smoker"].map({
        "yes": 1,
        "no": 0
    })

    df["smoker_x_obese"] = (
        smoker_flag * df["is_obese"]
    )

    # 5. Missing BMI indicator
    df["bmi_missing"] = (
        df["bmi"].isna().astype(int)
    )

    return df
