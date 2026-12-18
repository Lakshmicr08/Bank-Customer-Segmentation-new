"""Bank Customer Segmentation Using Deep Learning - Streamlit application.

Run with:   streamlit run app.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import charts, config, inference, pipeline, preprocessing as pp, report, segmentation as seg, storage, ui

st.set_page_config(page_title="Bank Customer Segmentation", page_icon="🏦", layout="wide")
ui.inject_css()

PAGES = ["🏠 Dashboard", "📂 Dataset Explorer", "🧹 Data Preprocessing", "🧠 Autoencoder Training",
         "🔬 Feature Extraction", "👥 Customer Segmentation", "📊 Model Evaluation",
         "🧪 Test a Customer", "ℹ️ About Project"]


# ----------------------------------------------------------------------------- state helpers
def get_results():
    if "results" not in st.session_state:
        st.session_state.results = None
        st.session_state.load_error = None
        if storage.artifacts_exist():
            try:
                with st.spinner("Loading saved models from disk (no retraining)..."):
                    st.session_state.results = storage.load_results()
            except Exception as e:  # noqa
                st.session_state.load_error = str(e)
    return st.session_state.results


def get_dataset():
    """Uploaded CSV if present, otherwise the default dataset in data/."""
    if st.session_state.get("upload_bytes") is not None:
        return pp.read_csv_any(st.session_state.upload_bytes), st.session_state.get("upload_name", "uploaded.csv")
    path = pp.find_default_dataset()
    if path is None:
        return None, None
    return pp.read_csv_any(path), path.name


def need_results():
    r = get_results()
    if r is None:
        st.warning("No trained model found yet. Open **🧠 Autoencoder Training** and click **Train Autoencoder** first.")
        if st.session_state.get("load_error"):
            st.error("Saved models exist but could not be loaded: " + st.session_state.load_error)
    return r


def seg_names(r):
    return {k: v["name"] for k, v in r["seg_desc"].items()}


def csv_bytes(df, index=True):
    return df.to_csv(index=index, index_label="row_id" if index else None).encode("utf-8")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="brand">🏦 Bank Analytics</div>'
                '<div class="brand-sub">Customer Segmentation · Deep Learning</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("---")
    res_side = get_results()
    if res_side is not None:
        st.markdown("✅ **Model ready**")
        st.caption(f"Trained: {res_side['metrics'].get('trained_at', '-')}")
    else:
        st.markdown("⚠️ **Model not trained yet**")
    st.caption("Autoencoder 17→12→8→5→8→12→17 + K-Means (k=4)")


# ----------------------------------------------------------------------------- pages
def page_dashboard():
    ui.hero("Bank Customer Segmentation", "Autoencoder feature extraction + K-Means clustering on credit-card customer behaviour")
    ui.flow([("Customer data", ""), ("Clean & split", ""), ("Impute + scale", ""),
             ("Autoencoder encoder 17→5", "hl"), ("K-Means (k=4)", "ml"), ("Customer segments", "")])
    r = get_results()
    if r is None:
        ui.explain("👋 Welcome! Start with <b>Dataset Explorer</b> to look at the data, then go to <b>Autoencoder Training</b> "
                   "and press <b>Train Autoencoder</b>. After training, every page fills with real results.")
        if st.session_state.get("load_error"):
            st.error("Saved models exist but could not be loaded: " + st.session_state.load_error)
        return
    m = r["metrics"]
    ui.cards([
        ("Total customers", f"{len(r['df_segments']):,}", "after cleaning", "#1F6FEB"),
        ("Customer segments", f"{m['n_clusters']}", "K-Means clusters", "#14B8A6"),
        ("Reconstruction MSE", f"{m['reconstruction_mse_test']:.4f}", "test set", "#F5A623"),
        ("Silhouette score", f"{m['silhouette_score']:.3f}", "higher is better", "#7C5CFF"),
        ("Davies-Bouldin", f"{m['davies_bouldin_index']:.3f}", "lower is better", "#EF4444"),
    ])
    st.write("")
    counts = r["df_segments"]["Cluster"].value_counts().sort_index()
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.cluster_bar(counts, seg_names(r)))
    c2.plotly_chart(charts.loss_curve(r["history"]))


def page_dataset():
    ui.hero("Dataset Explorer", "Inspect the customer dataset or upload your own CSV")
    up = st.file_uploader("Upload a CSV dataset (must contain the 17 CC GENERAL feature columns)", type=["csv"])
    if up is not None and st.session_state.get("upload_name") != up.name:
        st.session_state.upload_bytes = up.getvalue()
        st.session_state.upload_name = up.name
        st.session_state.pop("prep", None)
    if st.session_state.get("upload_bytes") is not None:
        if st.button("Use the default dataset instead"):
            st.session_state.upload_bytes = None
            st.session_state.pop("prep", None)
            st.rerun()
    df, name = get_dataset()
    if df is None:
        st.error("No dataset found. Copy **CC GENERAL.csv** into the `data` folder (or upload a CSV above).")
        return
    st.success(f"Using dataset: **{name}**")
    missing = pp.missing_feature_columns(df)
    if missing:
        st.error("This dataset is missing required columns: " + ", ".join(missing))
    ui.cards([("Rows", f"{df.shape[0]:,}", "customers", "#1F6FEB"),
              ("Columns", f"{df.shape[1]}", "original columns", "#14B8A6"),
              ("Missing values", f"{int(df.isna().sum().sum()):,}", "total cells", "#F5A623"),
              ("Duplicate rows", f"{int(df.duplicated().sum()):,}", "full-row duplicates", "#EF4444")])
    st.write("")
    t1, t2, t3, t4, t5 = st.tabs(["Preview", "Statistics", "Missing values", "Distribution", "Correlation"])
    with t1:
        st.dataframe(df.head(50))
        st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values}))
    with t2:
        st.dataframe(df.describe().T)
    with t3:
        miss = df.isna().sum()
        miss = miss[miss > 0]
        if miss.empty:
            st.info("No missing values.")
        else:
            st.plotly_chart(charts.missing_bar(miss.to_dict()))
    with t4:
        num = [c for c in df.columns if c in config.FEATURES]
        if num:
            f = st.selectbox("Feature", num)
            st.plotly_chart(charts.single_hist(df[f].dropna(), f))
    with t5:
        num = [c for c in df.columns if c in config.FEATURES]
        if len(num) > 1:
            st.plotly_chart(charts.corr_heatmap(df[num]))


def page_preprocessing():
    ui.hero("Data Preprocessing", "Cleaning, splitting, median imputation and standardisation - fitted on training data only")
    df, name = get_dataset()
    if df is None:
        st.error("No dataset found. Put CC GENERAL.csv in the `data` folder or upload one in Dataset Explorer.")
        return
    ui.explain("<b>Why split first?</b> The imputer and scaler learn statistics (median, mean, standard deviation). "
               "If they saw the test data, information would leak from test to train. So we split first and fit them on the training data only.")
    if st.button("▶ Run preprocessing pipeline", type="primary"):
        class R:
            def __init__(self):
                self.box = st.status("Running preprocessing...", expanded=True)
            def step(self, n, total, title): self.box.write(f"**Step {n}:** {title}")
            def log(self, msg): self.box.write(f"&nbsp;&nbsp;↳ {msg}")
            def epoch(self, *a): pass
        rep = R()
        try:
            st.session_state.prep = pipeline.run_preprocessing(df, rep, total=4)
            rep.box.update(label="Preprocessing complete ✅", state="complete")
        except Exception as e:  # noqa
            rep.box.update(label="Preprocessing failed", state="error")
            st.error(str(e))
            return
    prep = st.session_state.get("prep")
    if prep is None:
        st.info("Click the button to run the pipeline and see the results.")
        return
    rp = prep["report"]
    ui.cards([("Original shape", f"{rp['raw_shape'][0]:,} × {rp['raw_shape'][1]}", "rows × columns", "#1F6FEB"),
              ("Cleaned shape", f"{rp['clean_shape'][0]:,} × {rp['clean_shape'][1]}", "CUST_ID removed", "#14B8A6"),
              ("Duplicates removed", f"{rp['duplicates_removed']}", "full-row duplicates", "#EF4444"),
              ("Missing values", f"{rp['total_missing']:,}", "median-imputed", "#F5A623")])
    st.write("")
    ui.cards([("Training set", f"{rp['train_size']:,}", "80 %", "#0B1F3A"),
              ("Testing set", f"{rp['test_size']:,}", "20 %", "#7C5CFF")])
    st.subheader("Missing values per feature")
    miss = {k: v for k, v in rp["missing_per_column"].items() if v > 0}
    if miss:
        st.plotly_chart(charts.missing_bar(miss))
    else:
        st.info("No missing values were found.")
    st.subheader("Before and after normalisation (training data)")
    f = st.selectbox("Feature", config.FEATURES)
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(charts.compare_hist(prep["train_imp"][f], prep["train_scaled"][f], f))
    comp = pd.DataFrame({"Before (mean)": prep["train_imp"].mean(), "Before (std)": prep["train_imp"].std(),
                         "After (mean)": prep["train_scaled"].mean(), "After (std)": prep["train_scaled"].std()})
    c2.dataframe(comp.round(4))
    st.caption("After StandardScaler every feature has mean ≈ 0 and standard deviation ≈ 1.")
    st.subheader("Downloads")
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Processed dataset", csv_bytes(prep["all_scaled"]), "processed_dataset.csv", "text/csv")
    d2.download_button("⬇ Training dataset", csv_bytes(prep["train_scaled"]), "train_dataset.csv", "text/csv")
    d3.download_button("⬇ Testing dataset", csv_bytes(prep["test_scaled"]), "test_dataset.csv", "text/csv")


class StreamlitReporter:
    """Shows the REAL backend steps. Receives callbacks from the pipeline."""
    def __init__(self, max_epochs):
        self.max_epochs = max_epochs
        self.total = len(pipeline.STEP_TITLES)
        self.cur = 0
        self.lines = []
        self.loss, self.val_loss = [], []
        self.bar = st.progress(0.0, text="Starting...")
        self.steps_box = st.empty()
        c1, c2 = st.columns([3, 2])
        self.chart_box = c1.empty()
        self.metric_box = c2.empty()
        self.log_box = st.empty()
        self._render_steps()

    def _render_steps(self):
        out = []
        for i, t in enumerate(pipeline.STEP_TITLES, start=1):
            icon = "✅" if i < self.cur else ("⏳" if i == self.cur else "⬜")
            out.append(f"{icon} **Step {i}:** {t}")
        self.steps_box.markdown("  \n".join(out))

    def step(self, n, total, title):
        self.cur = n
        self.bar.progress((n - 1) / total, text=f"Step {n}/{total}: {title}")
        self._render_steps()
        self.log(f"[Step {n}/{total}] {title}")

    def log(self, msg):
        self.lines.append(f"{time.strftime('%H:%M:%S')}  {msg}")
        self.log_box.code("\n".join(self.lines[-16:]), language=None)

    def epoch(self, epoch, max_epochs, logs):
        self.loss.append(logs.get("loss", float("nan")))
        self.val_loss.append(logs.get("val_loss", float("nan")))
        frac = (self.cur - 1 + (epoch + 1) / max_epochs) / self.total
        self.bar.progress(min(frac, 0.99), text=f"Step {self.cur}/{self.total}: epoch {epoch + 1}/{max_epochs}")
        self.log(f"Epoch {epoch + 1}/{max_epochs}  loss={self.loss[-1]:.5f}  val_loss={self.val_loss[-1]:.5f}")
        self.chart_box.plotly_chart(charts.live_loss(self.loss, self.val_loss), key=f"live_{epoch}_{time.time()}")
        self.metric_box.markdown(ui.card_html("Epoch", f"{epoch + 1} / {max_epochs}",
                                              f"train {self.loss[-1]:.5f} · val {self.val_loss[-1]:.5f}"),
                                 unsafe_allow_html=True)

    def finish(self):
        self.cur = self.total + 1
        self._render_steps()
        self.bar.progress(1.0, text="Completed ✅")


def page_training():
    ui.hero("Autoencoder Training", "Build, train and save the 17 → 5 → 17 Autoencoder - every step runs for real")
    ui.flow([("Input 17", ""), ("Dense 12", ""), ("Dense 8", ""), ("Bottleneck 5", "hl"),
             ("Dense 8", "ml"), ("Dense 12", "ml"), ("Output 17", "")])
    st.plotly_chart(charts.architecture_figure())
    with st.expander("Layer table and training configuration"):
        st.dataframe(pd.DataFrame([
            {"Layer": "Input", "Units": 17, "Activation": "-", "Role": "Scaled customer features"},
            {"Layer": "Dense", "Units": 12, "Activation": "ReLU", "Role": "Encoder"},
            {"Layer": "Dense", "Units": 8, "Activation": "ReLU", "Role": "Encoder"},
            {"Layer": "Dense (bottleneck)", "Units": 5, "Activation": "ReLU", "Role": "Latent features"},
            {"Layer": "Dense", "Units": 8, "Activation": "ReLU", "Role": "Decoder"},
            {"Layer": "Dense", "Units": 12, "Activation": "ReLU", "Role": "Decoder"},
            {"Layer": "Dense (output)", "Units": 17, "Activation": "Linear", "Role": "Reconstruction"},
        ]))
        st.markdown("**Optimizer:** Adam · **Loss:** Mean Squared Error · **Batch size:** 64 · "
                    "**Max epochs:** 100 · **Early stopping** on validation loss · **Validation data:** testing set")
    df, name = get_dataset()
    if df is None:
        st.error("No dataset found. Put CC GENERAL.csv in the `data` folder or upload one in Dataset Explorer.")
        return
    st.markdown(f"Dataset: **{name}** ({df.shape[0]:,} rows)")
    c1, c2 = st.columns(2)
    max_epochs = c1.number_input("Maximum epochs", 1, 100, config.MAX_EPOCHS)
    patience = c2.number_input("Early-stopping patience", 1, 50, config.PATIENCE)
    if get_results() is not None:
        st.info("A trained model already exists and is loaded. Training again will back up the old files to `backups/` and replace them.")
    if st.button("🚀 Train Autoencoder", type="primary"):
        rep = StreamlitReporter(int(max_epochs))
        try:
            results, _ = pipeline.run_training_pipeline(df, int(max_epochs), int(patience), rep)
        except ImportError as e:
            st.error(f"TensorFlow is not installed or failed to import: {e}")
            return
        except Exception as e:  # noqa
            st.error(f"Training failed: {e}")
            raise
        rep.finish()
        st.session_state.results = results
        st.session_state.load_error = None
        st.session_state.train_log = rep.lines
        st.success("Training complete. All models were saved to the `models` folder.")
        st.balloons()
    r = get_results()
    if r is not None:
        m = r["metrics"]
        st.subheader("Latest training result")
        ui.cards([("Epochs run", f"{m['epochs_run']}", "early stopping" if m["stopped_early"] else "max reached", "#1F6FEB"),
                  ("Final training loss", f"{m['final_train_loss']:.5f}", "MSE", "#14B8A6"),
                  ("Final validation loss", f"{m['final_val_loss']:.5f}", "MSE", "#F5A623"),
                  ("Reconstruction MSE", f"{m['reconstruction_mse_test']:.5f}", "test set", "#7C5CFF")])
        st.plotly_chart(charts.loss_curve(r["history"]))
        if st.session_state.get("train_log"):
            with st.expander("Full training log"):
                st.code("\n".join(st.session_state.train_log), language=None)


def page_features():
    ui.hero("Feature Extraction", "The encoder compresses 17 customer features into 5 latent features")
    r = need_results()
    if r is None:
        return
    ui.cards([("Original dimensionality", "17", "customer features", "#1F6FEB"),
              ("Encoded dimensionality", "5", "latent features", "#F5A623"),
              ("Compression", "3.4 : 1", "17 ÷ 5", "#14B8A6")])
    st.write("")
    ui.flow([("17 original features", ""), ("Dense 12 → Dense 8", ""), ("5 latent features", "hl"),
             ("Dense 8 → Dense 12", "ml"), ("17 reconstructed features", "")])
    ui.explain("The encoder squeezes each customer into 5 numbers. The decoder then tries to rebuild the original 17 numbers "
               "from those 5. If the rebuilt values are close to the originals, the 5 latent features must have kept the "
               "important behaviour information - that is why they are good inputs for clustering.")
    n = st.slider("Number of sample customers", 5, 30, 10)
    ids = r["df_encoded"].index[:n]
    c1, c2 = st.columns([3, 2])
    c1.markdown("**Original input features (17)**")
    c1.dataframe(r["df_segments"].loc[ids, config.FEATURES].round(2))
    c2.markdown("**Extracted features (5)**")
    c2.dataframe(r["df_encoded"].loc[ids, [f"Latent_{i + 1}" for i in range(5)]].round(4))
    st.subheader("Watch one customer go through the Autoencoder")
    test_ids = list(r["df_test"].index[:300])
    rid = st.selectbox("Choose a test customer (row id)", test_ids)
    x = r["df_processed"].loc[[rid], config.FEATURES].values.astype("float32")
    z = r["encoder"].predict(x, verbose=0)[0]
    xr = r["autoencoder"].predict(x, verbose=0)[0]
    st.plotly_chart(charts.recon_compare(x[0], xr, config.FEATURES))
    c3, c4 = st.columns(2)
    c3.plotly_chart(charts.latent_bar(z))
    c4.markdown(ui.card_html("Reconstruction error (this customer)", f"{float(np.mean((x[0] - xr) ** 2)):.5f}",
                             "mean squared error", "#7C5CFF"), unsafe_allow_html=True)
    st.download_button("⬇ Download extracted features", csv_bytes(r["df_encoded"]), "encoded_features.csv", "text/csv")


def page_segmentation():
    ui.hero("Customer Segmentation", "K-Means clustering (k = 4) on the Autoencoder's 5 latent features")
    r = need_results()
    if r is None:
        return
    df = r["df_segments"]
    names = seg_names(r)
    counts = df["Cluster"].value_counts().sort_index()
    ui.cards([("Total customers", f"{len(df):,}", "", "#1F6FEB"),
              ("Customer segments", f"{len(counts)}", "", "#14B8A6")] +
             [(f"Cluster {k}", f"{v:,}", f"{v / len(df) * 100:.1f}% of customers", ui.SEG_BORDERS[k % 6])
              for k, v in counts.items()])
    st.write("")
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.cluster_bar(counts, names))
    c2.plotly_chart(charts.cluster_pie(counts, names))
    st.subheader("Customer segmentation scatter plot")
    from sklearn.decomposition import PCA
    lat_cols = [f"Latent_{i + 1}" for i in range(5)]
    Z = r["df_encoded"][lat_cols].values
    mode = st.radio("View", ["2-D projection of the 5 latent features (visualisation only)",
                             "Pick two latent features"], horizontal=True)
    if mode.startswith("2-D"):
        xy = PCA(n_components=2, random_state=config.SEED).fit_transform(Z)
        xl, yl = "Projection axis 1", "Projection axis 2"
        st.caption("A 5-D space cannot be drawn directly, so a 2-D projection is used ONLY for display. "
                   "Clustering itself is done in the full 5-D Autoencoder space.")
    else:
        a, b = st.columns(2)
        la = a.selectbox("X axis", lat_cols, index=0)
        lb = b.selectbox("Y axis", lat_cols, index=1)
        xy = r["df_encoded"][[la, lb]].values
        xl, yl = la, lb
    st.plotly_chart(charts.scatter_segments(xy, r["df_encoded"]["Cluster"].values, names, xl, yl))
    st.subheader("Cluster-wise averages")
    prof = seg.cluster_profile(df)
    show = prof[["Customers", "Percent", "BALANCE", "PURCHASES", "PAYMENTS", "CASH_ADVANCE"]].copy()
    show.index = [names[k] for k in show.index]
    st.dataframe(show.round(2))
    st.plotly_chart(charts.segment_avg_bars(df, names))
    with st.expander("Averages of all 17 features per cluster"):
        full = prof.copy()
        full.index = [names[k] for k in full.index]
        st.dataframe(full.round(3))
    st.subheader("Segment descriptions (generated from the real cluster statistics)")
    for k, d in sorted(r["seg_desc"].items()):
        ui.seg_card(d["name"], d["text"], k)
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Customer segmentation results", csv_bytes(df), "customer_segments.csv", "text/csv")
    d2.download_button("⬇ Cluster profile", csv_bytes(prof), "cluster_profile.csv", "text/csv")


def page_evaluation():
    ui.hero("Model Evaluation", "All numbers below were calculated during training - none are hard-coded")
    r = need_results()
    if r is None:
        return
    m = r["metrics"]
    ui.cards([("Reconstruction MSE", f"{m['reconstruction_mse_test']:.5f}", "test set", "#F5A623"),
              ("Silhouette score", f"{m['silhouette_score']:.4f}", "higher is better", "#7C5CFF"),
              ("Davies-Bouldin", f"{m['davies_bouldin_index']:.4f}", "lower is better", "#EF4444")])
    st.write("")
    ui.cards([("Training loss", f"{m['final_train_loss']:.5f}", "final epoch", "#1F6FEB"),
              ("Validation loss", f"{m['final_val_loss']:.5f}", "final epoch", "#14B8A6"),
              ("Train reconstruction MSE", f"{m['reconstruction_mse_train']:.5f}", "after best weights", "#0B1F3A"),
              ("Epochs run", f"{m['epochs_run']}", f"of max {m['max_epochs']}", "#64748B")])
    st.subheader("What do these metrics mean?")
    sil, dbi = m["silhouette_score"], m["davies_bouldin_index"]
    sil_word = "strong" if sil > 0.5 else "reasonable" if sil > 0.25 else "weak"
    dbi_word = "good (clusters are well separated)" if dbi < 1 else "moderate" if dbi < 1.5 else "high (clusters overlap)"
    with st.expander("Reconstruction MSE - how well did the Autoencoder compress the data?", expanded=True):
        st.write("The Autoencoder squeezes 17 features into 5 and rebuilds them. MSE is the average squared difference between "
                 "the original and rebuilt values (data are standardised). **Lower = the 5 latent features kept more "
                 f"information.** Your test MSE is **{m['reconstruction_mse_test']:.5f}**.")
    with st.expander("Silhouette score - are customers placed in the right group?", expanded=True):
        st.write("For each customer it compares the distance to its own cluster with the distance to the nearest other cluster. "
                 "It ranges from -1 to 1; **higher is better**. Rule of thumb: above 0.5 strong, 0.25-0.5 reasonable, "
                 f"below 0.25 weak. Your score is **{sil:.4f}**, which is a **{sil_word}** structure by that rule of thumb.")
    with st.expander("Davies-Bouldin index - how different are the clusters?", expanded=True):
        st.write("It measures how similar each cluster is to its most similar neighbour (spread inside vs distance between). "
                 f"**Lower is better** (0 is perfect). Your index is **{dbi:.4f}**, which is **{dbi_word}** by the usual rule of thumb (< 1 is good).")
    st.subheader("Training and validation loss")
    st.plotly_chart(charts.loss_curve(r["history"]))
    ui.explain("If both curves fall and stay close together, the model is learning well and not over-fitting. "
               "A large gap (validation much higher than training) would indicate over-fitting.")
    c1, c2 = st.columns(2)
    X_test = r["df_test"][config.FEATURES].values.astype("float32")
    rec = r["autoencoder"].predict(X_test, verbose=0)
    errs = np.mean((X_test - rec) ** 2, axis=1)
    c1.subheader("Reconstruction error")
    c1.plotly_chart(charts.recon_hist(errs))
    c2.subheader("Error per feature")
    c2.plotly_chart(charts.per_feature_bar(m["per_feature_test_mse"]))
    st.subheader("Cluster quality")
    if "sil_samples" not in st.session_state or st.session_state.get("sil_stamp") != m["trained_at"]:
        from sklearn.metrics import silhouette_samples
        Z = r["df_encoded"][[f"Latent_{i + 1}" for i in range(5)]].values
        st.session_state.sil_samples = silhouette_samples(Z, r["df_encoded"]["Cluster"].values)
        st.session_state.sil_stamp = m["trained_at"]
    per = pd.Series(st.session_state.sil_samples, index=r["df_encoded"].index).groupby(r["df_encoded"]["Cluster"]).mean()
    st.plotly_chart(charts.silhouette_bar(per, seg_names(r)))
    st.download_button("⬇ Download evaluation metrics", json.dumps(m, indent=2).encode("utf-8"),
                       "evaluation_metrics.json", "application/json")


def page_test_customer():
    ui.hero("Test a New Customer", "Uses the SAVED imputer, scaler, encoder and K-Means - no retraining")
    r = need_results()
    if r is None:
        return
    df_seg = r["df_segments"]
    med = df_seg[config.FEATURES].median()
    names = seg_names(r)
    ui.flow([("Enter / upload data", ""), ("Validate", ""), ("Imputer", ""), ("Scaler", ""),
             ("Encoder 17→5", "hl"), ("K-Means.predict", "ml"), ("Segment", "")])
    tab1, tab2, tab3 = st.tabs(["✍️ Enter manually", "📄 Upload a single-customer CSV", "📚 Batch prediction (many customers)"])
    row, ready = None, False
    with tab1:
        with st.form("manual"):
            st.caption("Default values are the dataset medians. Tick a feature in the list below to leave it missing "
                       "(the saved imputer will fill it).")
            cols = st.columns(3)
            vals = {}
            for i, f in enumerate(config.FEATURES):
                is_ratio = "FREQUENCY" in f or f == "PRC_FULL_PAYMENT"
                if is_ratio:
                    vals[f] = cols[i % 3].number_input(f, 0.0, 1.0, float(round(med[f], 3)), 0.01, key=f"in_{f}")
                elif f in ("CASH_ADVANCE_TRX", "PURCHASES_TRX", "TENURE"):
                    vals[f] = cols[i % 3].number_input(f, 0.0, 1000.0, float(round(med[f])), 1.0, key=f"in_{f}")
                else:
                    vals[f] = cols[i % 3].number_input(f, 0.0, 1e7, float(round(med[f], 2)), 10.0, key=f"in_{f}")
            blanks = st.multiselect("Leave these features missing (imputer will fill them)", config.FEATURES)
            go_manual = st.form_submit_button("Predict segment", type="primary")
        if go_manual:
            d = {f: (np.nan if f in blanks else vals[f]) for f in config.FEATURES}
            row, errs, warns = inference.validate_customer(pd.DataFrame([d]))
            ready = True
    with tab2:
        tmpl = pd.DataFrame([med.round(3).to_dict()])
        st.download_button("⬇ Download CSV template (median customer)", tmpl.to_csv(index=False).encode("utf-8"),
                           "customer_template.csv", "text/csv")
        up = st.file_uploader("Upload CSV with ONE customer (17 feature columns; CUST_ID optional) - prediction runs automatically", type=["csv"], key="cust_up")
        if up is not None and not go_manual:
            st.info(f"File read: **{up.name}** - predicting automatically. Scroll down for the result.")
            row, errs, warns = inference.validate_customer(pp.read_csv_any(up.getvalue()))
            ready = True
    with tab3:
        st.caption("Upload a CSV with MANY customers (17 feature columns; CUST_ID optional). Every row is predicted automatically.")
        bup = st.file_uploader("Upload CSV with many customers", type=["csv"], key="batch_up")
        if bup is not None:
            try:
                bdf = inference.predict_batch(r, pp.read_csv_any(bup.getvalue()))
            except ValueError as e:
                st.error(str(e))
            else:
                bdf["Segment"] = bdf["Cluster"].map(names)
                bcounts = bdf["Cluster"].value_counts().sort_index()
                st.success(f"Predicted {len(bdf):,} customers using the saved models (no retraining).")
                ui.cards([("Customers predicted", f"{len(bdf):,}", "rows in your file", "#1F6FEB"),
                          ("Segments found", f"{len(bcounts)}", "of 4", "#14B8A6"),
                          ("Avg reconstruction error", f"{bdf['Reconstruction_Error'].mean():.4f}", "lower = more typical", "#7C5CFF")])
                st.plotly_chart(charts.cluster_bar(bcounts, names))
                st.plotly_chart(charts.segment_avg_bars(bdf, names))
                from sklearn.decomposition import PCA
                lat = [f"Latent_{i + 1}" for i in range(5)]
                pca = PCA(n_components=2, random_state=config.SEED).fit(r["df_encoded"][lat].values)
                st.plotly_chart(charts.batch_scatter(pca.transform(r["df_encoded"][lat].values[:3000]),
                                                     pca.transform(bdf[lat].values),
                                                     bdf["Cluster"].values, names))
                st.plotly_chart(charts.batch_error_hist(bdf["Reconstruction_Error"].values))
                st.dataframe(bdf)
                st.download_button("⬇ Download batch predictions", bdf.to_csv(index=False).encode("utf-8"),
                                   "batch_predictions.csv", "text/csv")

    if not ready:
        return
    for w in warns:
        st.warning(w)
    if errs:
        for e in errs:
            st.error(e)
        return
    out = inference.predict_customer(r, row)
    k = out["cluster"]
    st.success(f"✅ Predicted customer segment: **{names[k]}**")
    ui.seg_card(names[k], r["seg_desc"][k]["text"], k)
    mean, std = seg.overall_stats(df_seg)
    st.subheader("Customer behaviour summary")
    for line in seg.customer_summary(out["imputed"].iloc[0], mean, std):
        st.markdown(f"- {line}")
    comp = pd.DataFrame({"This customer": out["imputed"].iloc[0],
                         "Segment average": df_seg[df_seg["Cluster"] == k][config.FEATURES].mean(),
                         "All-customer average": mean}).loc[seg.KEY_FEATURES]
    st.dataframe(comp.round(2))
    st.subheader("Graph for this customer")
    z_c = (out["imputed"].iloc[0] - mean) / std
    z_s = (df_seg[df_seg["Cluster"] == k][config.FEATURES].mean() - mean) / std
    st.plotly_chart(charts.customer_vs_segment(z_c, z_s, names[k]))
    st.caption("Bars above 0 mean higher than the average customer; below 0 means lower. "
               "If the blue bars follow the orange bars, the customer fits its segment well.")
    st.subheader("Backend process for this customer")
    with st.expander("1 · Validated input (feature names and order match training)", expanded=False):
        st.dataframe(out["raw"].T.rename(columns={0: "Value"}))
    with st.expander("2 · After saved imputer (missing values filled with training medians)"):
        st.dataframe(out["imputed"].T.rename(columns={0: "Value"}).round(4))
    with st.expander("3 · After saved scaler (standardised)"):
        st.dataframe(out["scaled"].T.rename(columns={0: "Value"}).round(4))
    st.markdown("**4 · Encoded features from the trained encoder (5 latent values)**")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame([out["latent"]], columns=[f"Latent_{i + 1}" for i in range(5)]).round(4))
    c2.markdown(ui.card_html("Reconstruction error", f"{out['recon_mse']:.5f}",
                             "how well the Autoencoder rebuilds this customer", "#7C5CFF"), unsafe_allow_html=True)
    st.plotly_chart(charts.distance_bar(out["distances"], names))
    st.caption(f"5 · K-Means picked cluster {k} because it has the smallest distance to this customer's latent point.")


def page_about():
    ui.hero("About Project", "Bank Customer Segmentation Using Deep Learning")
    st.markdown("""
**Problem.** A bank wants to understand customer purchasing patterns and transaction behaviour from historical data.
An **Autoencoder** extracts compact features and **K-Means** groups customers by financial behaviour.

**Dataset.** Kaggle *Credit Card Dataset for Clustering* (`CC GENERAL.csv`): 8,950 customers, 18 columns, 17 numeric features after removing `CUST_ID`.

**Technology.** Python · Streamlit · TensorFlow/Keras · Pandas · NumPy · Scikit-learn · Plotly.
""")
    ui.flow([("CSV", ""), ("Clean", ""), ("Split 80/20", ""), ("Impute + Scale (train only)", ""),
             ("Autoencoder", "hl"), ("5 latent features", "hl"), ("K-Means k=4", "ml"), ("Evaluate", ""), ("Save models", "")])
    with st.expander("Saved files"):
        st.markdown("`models/`: autoencoder_model.keras · encoder_model.keras · scaler.pkl · imputer.pkl · "
                    "kmeans_model.pkl · feature_names.json · evaluation_metrics.json  \n"
                    "`outputs/`: processed / train / test datasets, encoded features, customer segments, history")
    with st.expander("Possible viva questions"):
        st.markdown("""
- **Why scale before the Autoencoder?** Features have very different ranges; scaling lets all of them contribute equally to the MSE loss.
- **Why fit the scaler on training data only?** To avoid data leakage from the test set.
- **Why a 5-neuron bottleneck?** It forces the network to keep only the most important information (17 → 5).
- **Why cluster the encoded features?** They are a compact, less noisy summary of customer behaviour.
- **Why is validation loss useful?** It shows whether the model generalises to unseen customers or over-fits.
- **What does the silhouette score tell us?** How well each customer fits its own cluster compared with the nearest other cluster.
- **Why not retrain for each new customer?** The saved imputer, scaler, encoder and K-Means model are applied directly.
""")
    st.subheader("Project report")
    r = get_results()
    st.caption("The report is filled with your real saved results." if r else "Train the model first to fill the report with real numbers.")
    md = report.build_report(r)
    st.download_button("⬇ Download project report (Markdown)", md.encode("utf-8"), "Project_Report.md", "text/markdown")
    with st.expander("Preview report"):
        st.markdown(md)


ROUTES = {PAGES[0]: page_dashboard, PAGES[1]: page_dataset, PAGES[2]: page_preprocessing,
          PAGES[3]: page_training, PAGES[4]: page_features, PAGES[5]: page_segmentation,
          PAGES[6]: page_evaluation, PAGES[7]: page_test_customer, PAGES[8]: page_about}
ROUTES[page]()
