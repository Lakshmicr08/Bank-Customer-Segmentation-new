"""Central configuration for the Bank Customer Segmentation project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
BACKUP_DIR = ROOT / "backups"
DEFAULT_DATASET = DATA_DIR / "CC GENERAL.csv"

ID_COLUMN = "CUST_ID"

# The 17 numerical features, in the exact order used for training.
FEATURES = [
    "BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
    "ONEOFF_PURCHASES_FREQUENCY", "PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX", "PURCHASES_TRX",
    "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE",
]
N_FEATURES = len(FEATURES)          # 17

# Autoencoder: 17 -> 12 -> 8 -> 5 -> 8 -> 12 -> 17
ENCODER_UNITS = (12, 8)
LATENT_DIM = 5
ARCH = (17, 12, 8, 5, 8, 12, 17)

N_CLUSTERS = 4
TEST_SIZE = 0.2
SEED = 42
MAX_EPOCHS = 100
BATCH_SIZE = 64
PATIENCE = 10

FILES = {
    "autoencoder": MODELS_DIR / "autoencoder_model.keras",
    "encoder": MODELS_DIR / "encoder_model.keras",
    "scaler": MODELS_DIR / "scaler.pkl",
    "imputer": MODELS_DIR / "imputer.pkl",
    "kmeans": MODELS_DIR / "kmeans_model.pkl",
    "features": MODELS_DIR / "feature_names.json",
    "metrics": MODELS_DIR / "evaluation_metrics.json",
}
OUT_FILES = {
    "processed": OUTPUT_DIR / "processed_dataset.csv",
    "train": OUTPUT_DIR / "train_dataset.csv",
    "test": OUTPUT_DIR / "test_dataset.csv",
    "encoded": OUTPUT_DIR / "encoded_features.csv",
    "segments": OUTPUT_DIR / "customer_segments.csv",
    "history": OUTPUT_DIR / "training_history.json",
    "cleaning": OUTPUT_DIR / "cleaning_report.json",
    "seg_desc": OUTPUT_DIR / "segment_descriptions.json",
}
