"""The complete backend workflow. Every step is REAL; the reporter only observes it."""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from . import config, preprocessing as pp, segmentation as seg, storage

STEP_TITLES = [
    "Loading customer dataset",
    "Cleaning data (duplicates, CUST_ID, missing-value check)",
    "Splitting training (80%) and testing (20%) data",
    "Imputing and normalizing features (fitted on training data only)",
    "Initializing Autoencoder (17-12-8-5-8-12-17)",
    "Training neural network",
    "Extracting encoded features (5-D latent space)",
    "Applying K-Means clustering (k = 4)",
    "Evaluating reconstruction loss and cluster quality",
    "Building customer segments and saving all models",
]


class NullReporter:
    def step(self, n, total, title): pass
    def log(self, msg): pass
    def epoch(self, epoch, max_epochs, logs): pass


def run_preprocessing(df_raw, rep=None, total=10):
    """Steps 1-4. Returns every intermediate object so the UI can display it."""
    rep = rep or NullReporter()

    rep.step(1, total, STEP_TITLES[0])
    rep.log(f"Dataset loaded: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")

    rep.step(2, total, STEP_TITLES[1])
    X, report = pp.clean_dataset(df_raw)
    rep.log(f"Duplicate rows removed: {report['duplicates_removed']}")
    rep.log(f"CUST_ID column removed: {report['id_column_removed']}")
    rep.log(f"Numeric feature matrix: {X.shape[0]:,} x {X.shape[1]}")
    rep.log(f"Missing values detected: {report['total_missing']} "
            f"(median imputation will be fitted on the training split)")

    rep.step(3, total, STEP_TITLES[2])
    train_raw, test_raw = pp.split_data(X)
    report["train_size"], report["test_size"] = len(train_raw), len(test_raw)
    rep.log(f"Training set: {len(train_raw):,} customers | Testing set: {len(test_raw):,} customers")

    rep.step(4, total, STEP_TITLES[3])
    imputer, scaler = pp.fit_preprocessors(train_raw)
    rep.log("Median imputer fitted on TRAINING data only")
    rep.log("StandardScaler fitted on TRAINING data only (no data leakage)")
    train_imp, train_sc = pp.apply_preprocessors(train_raw, imputer, scaler)
    test_imp, test_sc = pp.apply_preprocessors(test_raw, imputer, scaler)
    all_imp, all_sc = pp.apply_preprocessors(X, imputer, scaler)
    rep.log("Imputer + scaler applied to training, testing and full dataset")

    return {
        "report": report, "X_clean": X,
        "train_raw": train_raw, "test_raw": test_raw,
        "train_imp": train_imp, "test_imp": test_imp, "all_imp": all_imp,
        "train_scaled": train_sc, "test_scaled": test_sc, "all_scaled": all_sc,
        "imputer": imputer, "scaler": scaler,
    }


def run_training_pipeline(df_raw, max_epochs=config.MAX_EPOCHS, patience=config.PATIENCE, rep=None):
    from . import model as M  # imported here so a missing TensorFlow gives a clear message

    rep = rep or NullReporter()
    total = len(STEP_TITLES)
    t0 = time.time()

    prep = run_preprocessing(df_raw, rep, total)
    X_train = prep["train_scaled"].values.astype("float32")
    X_test = prep["test_scaled"].values.astype("float32")
    X_all = prep["all_scaled"].values.astype("float32")

    rep.step(5, total, STEP_TITLES[4])
    autoencoder, encoder = M.build_autoencoder()
    rep.log("Architecture: 17 -> 12 -> 8 -> 5 -> 8 -> 12 -> 17 | Optimizer: Adam | Loss: MSE")
    rep.log(f"Total trainable parameters: {autoencoder.count_params():,}")

    rep.step(6, total, STEP_TITLES[5])
    rep.log(f"Training: max {max_epochs} epochs, batch size {config.BATCH_SIZE}, "
            f"early stopping patience {patience}, validation data = testing set")
    t_train = time.time()
    history = M.train_autoencoder(autoencoder, X_train, X_test, max_epochs=max_epochs,
                                  patience=patience, on_epoch=rep.epoch)
    epochs_run = len(history["loss"])
    best_val = min(history["val_loss"])
    rep.log(f"Training finished after {epochs_run} epochs "
            f"({'early stopping' if epochs_run < max_epochs else 'max epochs reached'}); "
            f"best val_loss = {best_val:.5f}; best weights restored")
    train_seconds = time.time() - t_train

    rep.step(7, total, STEP_TITLES[6])
    Z_train = encoder.predict(X_train, verbose=0)
    Z_test = encoder.predict(X_test, verbose=0)
    Z_all = encoder.predict(X_all, verbose=0)
    rep.log(f"Encoder output shape: {Z_all.shape} (17 features compressed to {Z_all.shape[1]})")

    rep.step(8, total, STEP_TITLES[7])
    kmeans = KMeans(n_clusters=config.N_CLUSTERS, n_init=10, random_state=config.SEED).fit(Z_train)
    labels = kmeans.predict(Z_all)
    rep.log(f"K-Means fitted on training latent features; inertia = {kmeans.inertia_:,.2f}")
    sizes = np.bincount(labels, minlength=config.N_CLUSTERS)
    rep.log("Customers per cluster: " + ", ".join(f"C{i}={int(s):,}" for i, s in enumerate(sizes)))

    rep.step(9, total, STEP_TITLES[8])
    recon_test = autoencoder.predict(X_test, verbose=0)
    recon_train = autoencoder.predict(X_train, verbose=0)
    mse_test = float(np.mean((X_test - recon_test) ** 2))
    mse_train = float(np.mean((X_train - recon_train) ** 2))
    per_feature = np.mean((X_test - recon_test) ** 2, axis=0)
    sil = float(silhouette_score(Z_all, labels))
    dbi = float(davies_bouldin_score(Z_all, labels))
    rep.log(f"Reconstruction MSE - train: {mse_train:.5f} | test: {mse_test:.5f}")
    rep.log(f"Silhouette score: {sil:.4f} | Davies-Bouldin index: {dbi:.4f}")

    rep.step(10, total, STEP_TITLES[9])
    latent_cols = [f"Latent_{i + 1}" for i in range(config.LATENT_DIM)]
    df_enc = pd.DataFrame(Z_all, columns=latent_cols, index=prep["all_scaled"].index)
    df_enc["Cluster"] = labels
    df_enc["Split"] = np.where(df_enc.index.isin(prep["train_scaled"].index), "train", "test")

    df_seg = prep["all_imp"].copy()
    df_seg["Cluster"] = labels
    seg_desc = seg.describe_segments(df_seg)
    df_seg["Segment"] = df_seg["Cluster"].map({k: v["name"] for k, v in seg_desc.items()})

    metrics = {
        "reconstruction_mse_test": mse_test,
        "reconstruction_mse_train": mse_train,
        "final_train_loss": history["loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_val_loss": best_val,
        "epochs_run": epochs_run,
        "max_epochs": max_epochs,
        "stopped_early": bool(epochs_run < max_epochs),
        "batch_size": config.BATCH_SIZE,
        "early_stopping_patience": patience,
        "silhouette_score": sil,
        "davies_bouldin_index": dbi,
        "kmeans_inertia": float(kmeans.inertia_),
        "n_clusters": config.N_CLUSTERS,
        "cluster_sizes": {str(i): int(s) for i, s in enumerate(sizes)},
        "per_feature_test_mse": {f: float(v) for f, v in zip(config.FEATURES, per_feature)},
        "total_parameters": int(autoencoder.count_params()),
        "training_seconds": round(train_seconds, 2),
        "total_pipeline_seconds": round(time.time() - t0, 2),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    backup = storage.backup_existing()
    if backup:
        rep.log(f"Previous models/outputs backed up to: {backup}")
    frames = {
        "processed": prep["all_scaled"], "train": prep["train_scaled"],
        "test": prep["test_scaled"], "encoded": df_enc, "segments": df_seg,
    }
    storage.save_all(autoencoder, encoder, prep["imputer"], prep["scaler"], kmeans,
                     metrics, frames, history, prep["report"], seg_desc)
    rep.log("Saved: autoencoder_model.keras, encoder_model.keras, scaler.pkl, imputer.pkl, "
            "kmeans_model.pkl, feature_names.json, evaluation_metrics.json")
    results = storage.load_results()
    rep.log("Verified: all saved components reload correctly from disk")
    rep.log("DONE - customer segments are ready.")
    return results, prep
