"""Data loading, cleaning, splitting, imputation and scaling.

Imputer and scaler are fitted on the TRAINING split only (no data leakage)
and then applied to the test split / whole dataset / new customers.
"""
import io

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config


def find_default_dataset():
    """Return the dataset path inside data/ (tolerates small file-name differences)."""
    if config.DEFAULT_DATASET.exists():
        return config.DEFAULT_DATASET
    if config.DATA_DIR.exists():
        csvs = sorted(config.DATA_DIR.glob("*.csv"))
        for c in csvs:
            n = c.name.lower().replace("_", " ")
            if "cc" in n and "general" in n:
                return c
        if csvs:
            return csvs[0]
    return None


def read_csv_any(source):
    """Read a CSV from a path, bytes, or an uploaded-file object."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        df = pd.read_csv(source)
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, encoding="latin-1")
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def missing_feature_columns(df):
    cols = [str(c).strip().upper() for c in df.columns]
    return [f for f in config.FEATURES if f not in cols]


def clean_dataset(df_raw):
    """Remove duplicates and CUST_ID, keep the 17 numeric features.

    Returns (X, report). Missing values are only DETECTED here; they are
    imputed later with a median imputer fitted on the training split.
    """
    df = df_raw.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    absent = [f for f in config.FEATURES if f not in df.columns]
    if absent:
        raise ValueError("Dataset is missing required columns: " + ", ".join(absent))

    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    id_removed = config.ID_COLUMN in df.columns
    X = df[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    X.index.name = "row_id"

    miss = X.isna().sum()
    report = {
        "raw_shape": list(df_raw.shape),
        "raw_columns": [str(c) for c in df_raw.columns],
        "duplicates_removed": n_dup,
        "after_dedup_shape": list(df.shape),
        "id_column_removed": bool(id_removed),
        "clean_shape": list(X.shape),
        "missing_per_column": {c: int(v) for c, v in miss.items()},
        "total_missing": int(miss.sum()),
        "extra_columns_ignored": [c for c in df.columns
                                  if c not in config.FEATURES and c != config.ID_COLUMN],
    }
    return X, report


def split_data(X):
    """80 % training / 20 % testing split (row ids are preserved in the index)."""
    train, test = train_test_split(X, test_size=config.TEST_SIZE,
                                   random_state=config.SEED, shuffle=True)
    return train, test


def fit_preprocessors(train_df):
    """Fit median imputer then StandardScaler on the training data only."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(train_df[config.FEATURES])
    train_imp = pd.DataFrame(imputer.transform(train_df[config.FEATURES]),
                             columns=config.FEATURES, index=train_df.index)
    scaler = StandardScaler().fit(train_imp)
    return imputer, scaler


def apply_preprocessors(df, imputer, scaler):
    """Return (imputed_dataframe, scaled_dataframe) using already-fitted objects."""
    imp = pd.DataFrame(imputer.transform(df[config.FEATURES]),
                       columns=config.FEATURES, index=df.index)
    sc = pd.DataFrame(scaler.transform(imp), columns=config.FEATURES, index=df.index)
    return imp, sc
