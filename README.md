# Bank Customer Segmentation Using Deep Learning
Autoencoder (17-12-8-5-8-12-17, TensorFlow/Keras) + K-Means (k=4) with a Streamlit dashboard.

## Setup (Windows, Command Prompt, Python 3.10 - 3.12 recommended)
1. Unzip this folder, open it in VS Code, open a terminal (Command Prompt).
2. Copy **CC GENERAL.csv** (from https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) into the `data` folder.
3. Run `setup.bat` (creates `venv` and installs requirements - takes a few minutes).
4. Run `run.bat` (or: `venv\Scripts\activate` then `streamlit run app.py`).
5. In the app open **Autoencoder Training** and press **Train Autoencoder**.
   After that, models are saved in `models\` and reloaded automatically next time.

## Optional
- `python train_cli.py` trains from the terminal.
- `python generate_report.py` writes `docs\Project_Report.md` with your real results.

## Folders
| Folder | Content |
|---|---|
| `data/` | put CC GENERAL.csv here |
| `models/` | autoencoder_model.keras, encoder_model.keras, scaler.pkl, imputer.pkl, kmeans_model.pkl, feature_names.json, evaluation_metrics.json |
| `outputs/` | processed/train/test datasets, encoded features, customer segments, history |
| `backups/` | automatic copies of old models before retraining |
| `src/` | pipeline code (preprocessing, model, segmentation, storage, inference, charts, report) |

## Test data
The `test_data` folder holds synthetic files for testing (NOT real results):
- `sample_CC_GENERAL_synthetic.csv` - 8,950 customers (upload on Dataset Explorer)
- `batch_test_200_customers.csv` - 200 customers (Test a Customer > Batch prediction)
- `single_customer_*.csv` - one customer each (Test a Customer > single-customer upload)
