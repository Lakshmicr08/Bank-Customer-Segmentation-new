"""Builds the project report (Markdown) using the REAL saved results."""
import time

from . import config, segmentation as seg

NA = "_(run 'Autoencoder Training' first to fill this in)_"


def build_report(results=None):
    m = results["metrics"] if results else None
    c = results["cleaning"] if results else None

    def v(key, f="{:.5f}"):
        return f.format(m[key]) if m else NA

    seg_text = NA
    cluster_table = NA
    if results:
        prof = seg.cluster_profile(results["df_segments"])
        rows = ["| Segment | Customers | % | Avg Balance | Avg Purchases | Avg Payments | Avg Cash Advance |",
                "|---|---|---|---|---|---|---|"]
        for k, r in prof.iterrows():
            rows.append(f"| {results['seg_desc'][int(k)]['name']} | {int(r['Customers']):,} | {r['Percent']:.2f} | "
                        f"{r['BALANCE']:,.1f} | {r['PURCHASES']:,.1f} | {r['PAYMENTS']:,.1f} | {r['CASH_ADVANCE']:,.1f} |")
        cluster_table = "\n".join(rows)
        seg_text = "\n\n".join(f"**{d['name']}** - {d['text']}" for _, d in sorted(results["seg_desc"].items()))

    shape = f"{c['raw_shape'][0]:,} x {c['raw_shape'][1]}" if c else NA
    clean = f"{c['clean_shape'][0]:,} x {c['clean_shape'][1]}" if c else NA

    return f"""# Bank Customer Segmentation Using Deep Learning

*Report generated on {time.strftime('%d %B %Y')} by the project application.*
*Numbers in this report are read from the saved model results - nothing is hard-coded.*

## 1. Abstract
Banks hold large amounts of customer transaction data but cannot manually understand every customer's behaviour.
This project applies an **Autoencoder** (a deep-learning model built with TensorFlow/Keras) to compress 17 credit-card
behaviour features into 5 meaningful latent features, and then groups customers into 4 segments using **K-Means clustering**.
The resulting segments are described using real cluster statistics. A Streamlit web application demonstrates the whole
pipeline, shows the backend process live, and can assign a new customer to a segment without retraining.

## 2. Introduction
Customer segmentation divides customers into groups with similar behaviour so that a bank can design targeted products,
credit limits, offers and risk policies. Classical clustering on many correlated features suffers from noise and the
"curse of dimensionality". Deep-learning autoencoders learn a compact representation that keeps the most important
information, which makes clustering easier.

## 3. Problem Statement
A bank wants to identify customer purchasing patterns and transaction behaviours from historical customer data. The task
is to extract meaningful customer features using an Autoencoder and group customers by financial behaviour with K-Means.

## 4. Objectives
1. Build a data-preprocessing pipeline without data leakage.
2. Design and train an Autoencoder (17-12-8-5-8-12-17) with TensorFlow/Keras.
3. Extract 5-dimensional latent features with the trained encoder.
4. Segment customers into 4 clusters with K-Means.
5. Evaluate with reconstruction MSE, Silhouette score and Davies-Bouldin index.
6. Provide an interactive dashboard that shows the real backend process and predicts new customers.

## 5. Literature Overview
- Hinton & Salakhutdinov (2006) showed that deep autoencoders reduce dimensionality better than linear methods such as PCA on many problems.
- MacQueen (1967) and Lloyd (1982) introduced the K-Means algorithm that partitions data into k clusters by minimising within-cluster variance.
- Rousseeuw (1987) introduced the silhouette coefficient, and Davies & Bouldin (1979) introduced the Davies-Bouldin index, for judging cluster quality.
- Kingma & Ba (2014) introduced the Adam optimiser used for training.
- Combining a learned (autoencoder) representation with a clustering algorithm is a common "deep clustering" approach for customer analytics.

## 6. Dataset Description
- Source: Kaggle - *Credit Card Dataset for Clustering* (https://www.kaggle.com/datasets/arjunbhasin2013/ccdata), file `CC GENERAL.csv`.
- Original shape used in this run: **{shape}**; after cleaning: **{clean}**.
- 17 numerical behaviour features (after removing `CUST_ID`):
  {", ".join(config.FEATURES)}.
- Duplicates removed: {c['duplicates_removed'] if c else NA}. Missing values detected: {c['total_missing'] if c else NA}
  (mainly `MINIMUM_PAYMENTS` and `CREDIT_LIMIT`).

## 7. Data Preprocessing
1. Load CSV and remove duplicate rows.
2. Remove the identifier column `CUST_ID` (it carries no behavioural information).
3. Keep the 17 numerical features in a fixed order.
4. **Split** into 80 % training and 20 % testing data (random_state = {config.SEED}):
   training = {c['train_size'] if c else NA}, testing = {c['test_size'] if c else NA}.
5. Fit a **median imputer** on the training data only, then apply it to all data.
6. Fit a **StandardScaler** on the training data only (zero mean, unit variance), then apply it to all data.
Fitting on the training split only prevents **data leakage**.

## 8. Autoencoder Architecture
```
Input(17) -> Dense(12, ReLU) -> Dense(8, ReLU) -> Bottleneck Dense(5, ReLU)
          -> Dense(8, ReLU)  -> Dense(12, ReLU) -> Output Dense(17, Linear)
```
Encoder = first half (17 -> 5). Decoder = second half (5 -> 17). Total trainable parameters: {m['total_parameters'] if m else NA}.

## 9. Training Methodology
- Optimizer: Adam. Loss: Mean Squared Error (reconstruction loss). Batch size: {config.BATCH_SIZE}. Maximum epochs: {config.MAX_EPOCHS}.
- Early stopping on validation loss (patience {m['early_stopping_patience'] if m else config.PATIENCE}, best weights restored).
- Validation data: the testing split.
- Epochs actually run: {m['epochs_run'] if m else NA}. Stopped early: {m['stopped_early'] if m else NA}.
- Final training loss: {v('final_train_loss')}; final validation loss: {v('final_val_loss')}; best validation loss: {v('best_val_loss')}.

## 10. Feature Extraction
The trained encoder converts each 17-feature customer into 5 latent features (compression ratio 3.4 : 1). These 5
numbers keep the information the decoder needs to rebuild the customer, so they act as a compact behavioural fingerprint.

## 11. K-Means Clustering
K-Means (k = {config.N_CLUSTERS}, n_init = 10, random_state = {config.SEED}) is fitted on the training customers' latent features and then
assigns every customer to the nearest cluster centre.

{cluster_table}

## 12. Evaluation Metrics
| Metric | Value | Meaning |
|---|---|---|
| Reconstruction MSE (test) | {v('reconstruction_mse_test')} | Average squared difference between the original and the rebuilt features. Lower = better compression quality. |
| Silhouette score | {v('silhouette_score', '{:.4f}')} | How well each customer fits its own cluster compared with others (-1 to 1, higher is better). |
| Davies-Bouldin index | {v('davies_bouldin_index', '{:.4f}')} | Average similarity between clusters (lower is better, 0 is ideal). |

## 13. System Architecture
```
CSV dataset -> Cleaning -> Train/Test split -> Imputer + Scaler (fit on train)
   -> Autoencoder training -> Encoder (5 latent features) -> K-Means (4 clusters)
   -> Evaluation -> Saved models (.keras / .pkl / .json) -> Streamlit dashboard
New customer -> validate -> imputer -> scaler -> encoder -> K-Means.predict -> segment
```

## 14. Web Application Implementation
Built with Python, Streamlit, TensorFlow/Keras, Pandas, NumPy, Scikit-learn and Plotly. Pages: Dashboard, Dataset Explorer,
Data Preprocessing, Autoencoder Training (live backend steps, logs and loss chart), Feature Extraction, Customer Segmentation,
Model Evaluation, Test a Customer and About Project. Trained components are saved in `models/` and loaded without retraining.

## 15. Results and Discussion
Training used {m['epochs_run'] if m else NA} epochs; test reconstruction MSE = {v('reconstruction_mse_test')}.
Silhouette = {v('silhouette_score', '{:.4f}')}, Davies-Bouldin = {v('davies_bouldin_index', '{:.4f}')}.

Segment descriptions (generated from the actual cluster statistics):

{seg_text}

## 16. Limitations
- Credit-card behaviour data is heavily skewed with outliers, which can affect StandardScaler and K-Means.
- The number of clusters (4) is fixed by the project specification rather than selected automatically.
- K-Means assumes roughly spherical clusters; results depend on random initialisation (fixed seed used).
- The dataset has no outcome labels, so segments cannot be validated against ground truth.
- The dataset is a single snapshot and does not capture changes in behaviour over time.

## 17. Future Enhancements
- Compare k values with elbow / silhouette analysis, and try Gaussian Mixture Models or DBSCAN.
- Try variational or sparse autoencoders and log-transform skewed features.
- Add time-series behaviour, and connect to a live database.
- Add explainability (feature importance per segment) and a REST API for the prediction service.

## 18. Conclusion
The project shows that an Autoencoder can compress 17 behavioural features into 5 latent features that still allow the
original data to be reconstructed, and that K-Means on these latent features produces interpretable customer segments.
The application exposes the real backend process and supports prediction for new customers without retraining.

## 19. References
1. G. E. Hinton and R. R. Salakhutdinov, "Reducing the Dimensionality of Data with Neural Networks," *Science*, vol. 313, 2006.
2. J. MacQueen, "Some methods for classification and analysis of multivariate observations," *Proc. 5th Berkeley Symposium*, 1967.
3. S. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Information Theory*, 1982.
4. P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," *J. Computational and Applied Mathematics*, 1987.
5. D. L. Davies and D. W. Bouldin, "A cluster separation measure," *IEEE Trans. Pattern Analysis and Machine Intelligence*, 1979.
6. D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," arXiv:1412.6980, 2014.
7. I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016.
8. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 2011.
9. A. Bhasin, "Credit Card Dataset for Clustering," Kaggle, https://www.kaggle.com/datasets/arjunbhasin2013/ccdata.

---
*Add your own screenshots of each dashboard page and the architecture diagram where indicated in your final document.*
"""
