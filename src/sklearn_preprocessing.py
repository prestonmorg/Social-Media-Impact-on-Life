from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CAT_COLS, NUM_COLS

def build_linear_preprocessor(num_cols=NUM_COLS, cat_cols=CAT_COLS) -> ColumnTransformer:
    """
    Preprocessing for linear scikit-learn model.

    Parameters:
    -----------
    num_cols : list of str, default=NUM_COLS
      The names of numerical columns in original dataframe.
    cat_cols : list of str, default=CAT_COLS
      The names of categorical columns in original dataframe.

    Returns:
    --------
    ColumnTransformer
      The fitted scikit-learn preprocessor object.
    """

    # The linear preprocessor consists of median imputation and scaling for the
    # numeric features, while a OneHotEncoder is used for the categorical ones.
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

def build_tree_preprocessor(num_cols=NUM_COLS, cat_cols=CAT_COLS) -> ColumnTransformer:
    """
    Preprocessing for tree scikit-learn model.

    Parameters:
    -----------
    num_cols : list of str, default=NUM_COLS
      The names of numerical columns in original dataframe.
    cat_cols : list of str, default=CAT_COLS
      The names of categorical columns in original dataframe.

    Returns:
    --------
    ColumnTransformer
      The fitted scikit-learn preprocessor object.
    """

    # The tree preprocessor consists of median imputation for numeric features
    # and a dense OneHotEncoder for the categorical ones.
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
        remainder="drop",
    )
