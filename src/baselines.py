from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
import pandas as pd

from .features import CAT_COLS, NUM_COLS
from .sklearn_preprocessing import (
    build_linear_preprocessor,
    build_tree_preprocessor,
)

FEATURE_COLS = NUM_COLS + CAT_COLS


# The first function in this file helps us create the pipelines for the baseline
# sci-kit learn classifiers we'll be using to compare against our custome neural
# network. Note that we use the sklearn_preprocessing file to aid in our pipelines.
def build_baseline_pipelines(num_cols=NUM_COLS, cat_cols=CAT_COLS) -> dict[str, Pipeline]:
    """
    Build scikit-learn preprocessing and estimator pipelines for baseline models.

    Parameters
    ----------
    num_cols : list of str, default=NUM_COLS
      Numerical feature columns (including binary indicators such as
      ``Late_Night_Usage``).
    cat_cols : list of str, default=CAT_COLS
      Categorical feature columns encoded inside each pipeline's
      ``ColumnTransformer``.

    Returns
    -------
    dict[str, Pipeline]
      Mapping from model key (``"logreg"``, ``"rf"``, ``"hgb"``) to an
      unfitted ``sklearn.pipeline.Pipeline`` combining column-specific
      preprocessing and the classifier.
    """
    linear_prep = build_linear_preprocessor(num_cols, cat_cols)
    tree_prep = build_tree_preprocessor(num_cols, cat_cols)

    return {
        "logreg": Pipeline([
            ("prep", linear_prep),
            ("clf", LogisticRegression(
                max_iter=1000, 
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "rf": Pipeline([
            ("prep", tree_prep),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "hgb": Pipeline([
            ("prep", tree_prep),
            ("clf", HistGradientBoostingClassifier(random_state=42)),
        ]),
    }

# Here is the function we use to evalaute the baseline sci-kit learn models we prepared
# from the previous function.
def evaluate_baselines(
    X_train, 
    y_train, 
    X_val, 
    y_val,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """
    Fit baseline scikit-learn pipelines on the training split and score them on validation.

    Parameters
    ----------
    X_train : pd.DataFrame
      Training feature DataFrame containing ``FEATURE_COLS``.
    y_train : np.ndarray
      Integer-encoded ground-truth class labels for ``X_train`` with shape
      ``(n_train,)``.
    X_val : pd.DataFrame
      Validation feature DataFrame containing ``FEATURE_COLS``.
    y_val : np.ndarray
      Integer-encoded ground-truth class labels for ``X_val`` with shape
      ``(n_val,)``.

    Returns
    -------
    results : pd.DataFrame
      Validation summary table sorted descending by ``val_macro_f1`` with
      columns ``model``, ``val_macro_f1``, ``val_weighted_f1``, and
      ``val_acc``.
    pipelines : dict[str, Pipeline]
      Dictionary of fitted ``Pipeline`` objects keyed by model name, ready
      for downstream diagnostics or final test evaluation.
    """
    pipelines = build_baseline_pipelines()
    rows = []

    # This is the main loop that fits each model and creates its own predictions
    # which then allows us to collect F1 and accuracy scores.
    for name, pipe in pipelines.items():
        pipe.fit(X_train[FEATURE_COLS], y_train)
        preds = pipe.predic(X_val[FEATURE_COLS])
        rows.append({
            "model": name,
            "val_macro_f1": f1_score(y_val, preds, average="macro"),
            "val_weighted_f1": f1_score(y_val, preds, average="weighted"),
            "val_acc": accuracy_score(y_val, preds),
        })

    results = (
        pd.DataFrame(rows)
        .sort_values("val_macro_f1", ascending=False)
        .reset_index(drop=True)
    )
    return results, pipelines
