"""app_diabetes_venkat_teja.py - custom project (Phase 5).

A supervised CLASSIFICATION case, applying the skills from the example
(app_case.py) to a new problem: predicting diabetes from health indicators.

How this differs from the example:
    - Task: classification (predict a 0/1 label) instead of regression.
    - Data: CDC BRFSS 2015 diabetes indicators (~70k rows) instead of 10 students.
    - Feature selection: rank all candidate features by correlation with the
      target and keep the strongest few (the theme of this module).
    - Scaling: standardize features so no large-range column dominates.
    - Model: LogisticRegression instead of LinearRegression.
    - Evaluation: accuracy, precision, and recall instead of MAE / R-squared.

Author: Venkat Teja Nallamothu
Date: 2026-07

Data Source:
- data/raw/diabetes.csv (Teboul, CDC BRFSS 2015; see data/raw/README.md)

Terminal command to run this file from the root project folder:

uv run python -m mlstudio.app_diabetes_venkat_teja
"""

# === Section 1a. DECLARE IMPORTS (BRING IN FREE CODE) ===

import logging
from typing import Final

from datafun_toolkit.logger import get_logger, log_header
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# === Section 1b. CONFIGURE LOGGER ONCE PER MODULE ===

LOG: logging.Logger = get_logger("ML", level="DEBUG")
log_header(LOG, "ML")

# === Section 1c. Global Constants and Configuration ===

DATASET_NAME: Final[str] = "diabetes"

# STEP 1. Pick the target variable we want to predict (0 = no diabetes, 1 = diabetes).

TARGET_COL: Final[str] = "Diabetes_binary"

# STEP 2. How many of the strongest features to keep during feature selection.

TOP_K_FEATURES: Final[int] = 8

# STEP 3. Test size and random state for reproducibility.

TEST_SIZE: Final[float] = 0.30
RANDOM_STATE: Final[int] = 42

# === Section 1d. Pandas Configuration for Display ===

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 120)


# === Section 2. Load the Data ===


def load_data() -> pd.DataFrame:
    """Load the diabetes dataset from the data/raw folder."""
    LOG.info(f"Loading dataset: {DATASET_NAME}")

    df: pd.DataFrame = pd.read_csv(f"data/raw/{DATASET_NAME}.csv")

    LOG.info(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    LOG.debug(f"\n{df.head()}")

    return df


# === Section 3. Inspect Data Shape and Structure ===


def inspect_basic(df: pd.DataFrame) -> None:
    """Inspect basic dataset structure and class balance."""
    LOG.info("Column names")
    LOG.debug(f"{list(df.columns)}")

    LOG.info(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")

    balance = df[TARGET_COL].value_counts(normalize=True).round(3).to_dict()
    LOG.info(f"Class balance (target={TARGET_COL}): {balance}")


# === Section 4. Check Data Quality ===


def check_quality(df: pd.DataFrame) -> None:
    """Check missing values and duplicate rows."""
    LOG.info(f"Missing values total: {int(df.isna().sum().sum())}")
    LOG.info(f"Duplicate row count: {int(df.duplicated().sum())}")


# === Section 5. Select Features (feature selection - the module theme) ===


def select_features(df: pd.DataFrame) -> list[str]:
    """Rank candidate features by absolute correlation with the target.

    Keep the TOP_K_FEATURES strongest. This is a simple, explainable feature
    selection method: features that move with the target are more likely to help.
    """
    LOG.info(f"Selecting top {TOP_K_FEATURES} features by correlation with target")

    corr: pd.Series = df.corr(numeric_only=True)[TARGET_COL].drop(TARGET_COL)  # type: ignore[assignment]
    ranked: pd.Series = corr.abs().sort_values(ascending=False)
    selected: list[str] = [str(name) for name in ranked.head(TOP_K_FEATURES).index]

    LOG.info(f"Selected features: {selected}")
    LOG.debug(f"\nCorrelation strength:\n{ranked.head(TOP_K_FEATURES).round(3)}")
    return selected


# === Section 6. Create a Clean View ===


def make_clean_view(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Create a cleaned view for modeling using the selected features."""
    LOG.info("Creating clean modeling view")

    df_clean: pd.DataFrame = df[feature_cols + [TARGET_COL]].dropna().copy()  # type: ignore[assignment]

    LOG.info(f"Clean view: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    return df_clean


# === Section 7. Train Supervised Model ===


def train_model(
    df_clean: pd.DataFrame, feature_cols: list[str]
) -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    """Train a scaled LogisticRegression classifier.

    Returns the fitted pipeline plus the held-out test set for later plotting.
    """
    LOG.info("Training LogisticRegression model (with StandardScaler)")

    x: pd.DataFrame = df_clean[feature_cols]  # type: ignore[assignment]
    y: pd.Series = df_clean[TARGET_COL]  # type: ignore[assignment]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,  # keep the 50/50 balance in both splits
    )

    # Scaling matters here because BMI and Age have far larger ranges than 0/1 flags.
    model: Pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    accuracy: float = float(accuracy_score(y_test, y_pred))
    precision: float = float(precision_score(y_test, y_pred))
    recall: float = float(recall_score(y_test, y_pred))

    LOG.info(f"Accuracy:  {accuracy:.3f}")
    LOG.info(f"Precision: {precision:.3f}")
    LOG.info(f"Recall:    {recall:.3f}")

    return model, x_test, y_test  # type: ignore[return-value]


# === Section 8. Predict One New Case ===


def predict_example(model: Pipeline, feature_cols: list[str]) -> None:
    """Predict diabetes status for one new higher-risk person."""
    LOG.info("Predicting one new case")

    # A plausible higher-risk profile; only the selected features are used.
    profile = {
        "GenHlth": 4.0,
        "HighBP": 1.0,
        "BMI": 32.0,
        "HighChol": 1.0,
        "Age": 10.0,
        "DiffWalk": 1.0,
        "PhysHlth": 15.0,
        "HeartDiseaseorAttack": 1.0,
    }
    new_case = pd.DataFrame([{col: profile.get(col, 0.0) for col in feature_cols}])

    predicted: int = int(model.predict(new_case[feature_cols])[0])
    probability: float = float(model.predict_proba(new_case[feature_cols])[0][1])

    LOG.info(f"New case:\n{new_case}")
    LOG.info(
        f"Predicted class: {predicted} (1 = diabetes), probability: {probability:.2f}"
    )


# === Section 9. Create Visualizations ===


def make_plots(
    df: pd.DataFrame,
    feature_cols: list[str],
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Create charts: feature selection strength and a confusion matrix."""
    LOG.info("Creating chart: feature correlation with target")

    corr: pd.Series = df.corr(numeric_only=True)[TARGET_COL]  # type: ignore[assignment]
    corr_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "correlation": [float(corr[col]) for col in feature_cols],  # type: ignore[arg-type]
        }
    ).sort_values("correlation", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    bar_plt: Axes = sns.barplot(data=corr_df, x="correlation", y="feature", ax=ax)
    bar_plt.set_title("Selected Features vs Diabetes (CLOSE chart to continue)")
    bar_plt.set_xlabel("Correlation with target")
    bar_plt.set_ylabel("Feature")

    LOG.info("Creating chart: confusion matrix")

    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_estimator(model, x_test, y_test, ax=ax)
    ax.set_title("Confusion Matrix (CLOSE chart to continue)")


# === Section 10. Summary ===


def summarize(
    df: pd.DataFrame, df_clean: pd.DataFrame, feature_cols: list[str]
) -> None:
    """Log a brief summary."""
    LOG.info("========================")
    LOG.info("SUMMARY")
    LOG.info("========================")
    LOG.info(f"Dataset: {DATASET_NAME}")
    LOG.info(f"Original rows: {df.shape[0]}")
    LOG.info(f"Clean rows: {df_clean.shape[0]}")
    LOG.info(f"Selected features: {feature_cols}")
    LOG.info(f"Target: {TARGET_COL}")


# === DEFINE THE MAIN FUNCTION THAT CALLS OTHER FUNCTIONS ===


def main() -> None:
    """Main function to run the supervised classification workflow."""
    log_header(LOG, "ML")

    LOG.info("========================")
    LOG.info("START main()")
    LOG.info("========================")

    LOG.info("Load dataset..............")
    df = load_data()

    LOG.info("Inspect dataset...........")
    inspect_basic(df)

    LOG.info("Check data quality........")
    check_quality(df)

    LOG.info("Select features...........")
    feature_cols = select_features(df)

    LOG.info("Create clean view.........")
    df_clean = make_clean_view(df, feature_cols)

    LOG.info("Train supervised model....")
    model, x_test, y_test = train_model(df_clean, feature_cols)

    LOG.info("Predict one case..........")
    predict_example(model, feature_cols)

    LOG.info("Create charts.............")
    make_plots(df, feature_cols, model, x_test, y_test)

    LOG.info("Summarize workflow........")
    summarize(df, df_clean, feature_cols)

    plt.show()

    LOG.info("========================")
    LOG.info("Executed successfully!")
    LOG.info("========================")


# === CONDITIONAL EXECUTION GUARD ===

if __name__ == "__main__":
    main()
