"""Optional: train from the command line (same pipeline the Streamlit app uses).

    python train_cli.py
    python train_cli.py --csv "data/CC GENERAL.csv" --epochs 100
"""
import argparse
import time

from src import config, pipeline, preprocessing as pp


class ConsoleReporter:
    def step(self, n, total, title):
        print(f"\n=== Step {n}/{total}: {title}")

    def log(self, msg):
        print("   ", msg)

    def epoch(self, epoch, max_epochs, logs):
        print(f"    Epoch {epoch + 1:>3}/{max_epochs}  loss={logs['loss']:.5f}  val_loss={logs['val_loss']:.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=config.PATIENCE)
    a = ap.parse_args()
    path = a.csv or pp.find_default_dataset()
    if not path:
        raise SystemExit("Dataset not found. Put CC GENERAL.csv in the data folder.")
    t = time.time()
    pipeline.run_training_pipeline(pp.read_csv_any(path), a.epochs, a.patience, ConsoleReporter())
    print(f"\nFinished in {time.time() - t:.1f}s. Models saved in: {config.MODELS_DIR}")
