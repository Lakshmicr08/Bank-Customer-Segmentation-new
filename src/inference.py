"""Predict the segment of a NEW customer using the SAVED models (no retraining)."""
import numpy as np
import pandas as pd

from . import config


def validate_customer(df):
    """Return (ordered_frame, errors, warnings). Feature names/order must match training."""
    errors, warnings = [], []
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    absent = [f for f in config.FEATURES if f not in df.columns]
    if absent:
        errors.append("Missing required columns: " + ", ".join(absent))
        return None, errors, warnings
    if len(df) == 0:
        errors.append("The file has no rows.")
        return None, errors, warnings
    if len(df) > 1:
        warnings.append(f"File has {len(df)} rows - only the first customer is used.")
    row = df.iloc[[0]][config.FEATURES].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    bad = [c for c in config.FEATURES if pd.isna(row.at[0, c]) and not pd.isna(df.iloc[0][c])]
    if bad:
        warnings.append("Non-numeric values treated as missing: " + ", ".join(bad))
    neg = [c for c in config.FEATURES if row.at[0, c] < 0]
    if neg:
        warnings.append("Negative values found (unusual for this dataset): " + ", ".join(neg))
    extra = [c for c in df.columns if c not in config.FEATURES and c != config.ID_COLUMN]
    if extra:
        warnings.append("Ignored extra columns: " + ", ".join(extra))
    return row, errors, warnings


def predict_customer(results, row):
    """row: 1-row DataFrame with the 17 features (NaN allowed -> imputed)."""
    feats = results["feature_names"]
    raw = row[feats]
    imputed = pd.DataFrame(results["imputer"].transform(raw), columns=feats)
    scaled = pd.DataFrame(results["scaler"].transform(imputed), columns=feats)
    x = scaled.values.astype("float32")
    z = results["encoder"].predict(x, verbose=0)
    recon = results["autoencoder"].predict(x, verbose=0)
    km = results["kmeans"]
    cluster = int(km.predict(z)[0])
    return {
        "raw": raw, "imputed": imputed, "scaled": scaled,
        "latent": z[0], "reconstruction": recon[0],
        "recon_mse": float(np.mean((x - recon) ** 2)),
        "cluster": cluster,
        "distances": km.transform(z)[0],
    }


def predict_batch(results, df_raw):
    """Predict the segment of MANY customers at once with the saved models."""
    df = df_raw.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    absent = [f for f in config.FEATURES if f not in df.columns]
    if absent:
        raise ValueError("Missing required columns: " + ", ".join(absent))
    if len(df) == 0:
        raise ValueError("The file has no rows.")
    feats = results["feature_names"]
    raw = df[feats].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    imputed = pd.DataFrame(results["imputer"].transform(raw), columns=feats)
    scaled = pd.DataFrame(results["scaler"].transform(imputed), columns=feats)
    x = scaled.values.astype("float32")
    z = results["encoder"].predict(x, verbose=0)
    recon = results["autoencoder"].predict(x, verbose=0)
    out = pd.DataFrame()
    if config.ID_COLUMN in df.columns:
        out[config.ID_COLUMN] = df[config.ID_COLUMN].values
    out = pd.concat([out, imputed], axis=1)
    for i in range(z.shape[1]):
        out[f"Latent_{i + 1}"] = z[:, i]
    out["Reconstruction_Error"] = np.mean((x - recon) ** 2, axis=1)
    out["Cluster"] = results["kmeans"].predict(z)
    return out
