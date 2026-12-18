"""Saving and loading every trained component, so the app never retrains on start-up."""
import json
import shutil
import time

import joblib
import pandas as pd

from . import config, model as M


def artifacts_exist():
    return all(p.exists() for p in config.FILES.values()) and all(
        p.exists() for p in config.OUT_FILES.values())


def backup_existing():
    """Copy existing models/outputs into backups/<timestamp>/ before overwriting."""
    existing = [p for p in list(config.FILES.values()) + list(config.OUT_FILES.values()) if p.exists()]
    if not existing:
        return None
    dest = config.BACKUP_DIR / time.strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    for p in existing:
        shutil.copy2(p, dest / p.name)
    return dest


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def save_all(autoencoder, encoder, imputer, scaler, kmeans, metrics, frames,
             history, cleaning_report, seg_desc):
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    M.save_keras(autoencoder, config.FILES["autoencoder"])
    M.save_keras(encoder, config.FILES["encoder"])
    joblib.dump(scaler, config.FILES["scaler"])
    joblib.dump(imputer, config.FILES["imputer"])
    joblib.dump(kmeans, config.FILES["kmeans"])
    _write_json(config.FILES["features"], list(config.FEATURES))
    _write_json(config.FILES["metrics"], metrics)
    for key, df in frames.items():
        df.to_csv(config.OUT_FILES[key], index_label="row_id")
    _write_json(config.OUT_FILES["history"], history)
    _write_json(config.OUT_FILES["cleaning"], cleaning_report)
    _write_json(config.OUT_FILES["seg_desc"], {str(k): v for k, v in seg_desc.items()})


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_results():
    """Load models + saved outputs from disk into one dictionary."""
    r = {
        "autoencoder": M.load_keras(config.FILES["autoencoder"]),
        "encoder": M.load_keras(config.FILES["encoder"]),
        "scaler": joblib.load(config.FILES["scaler"]),
        "imputer": joblib.load(config.FILES["imputer"]),
        "kmeans": joblib.load(config.FILES["kmeans"]),
        "feature_names": _read_json(config.FILES["features"]),
        "metrics": _read_json(config.FILES["metrics"]),
        "history": _read_json(config.OUT_FILES["history"]),
        "cleaning": _read_json(config.OUT_FILES["cleaning"]),
        "seg_desc": {int(k): v for k, v in _read_json(config.OUT_FILES["seg_desc"]).items()},
    }
    for key in ("processed", "train", "test", "encoded", "segments"):
        r["df_" + key] = pd.read_csv(config.OUT_FILES[key], index_col="row_id")
    return r
