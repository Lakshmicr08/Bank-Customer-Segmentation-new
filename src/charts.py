"""Plotly figures used by the dashboard."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import config

NAVY, BLUE, TEAL, AMBER, PURPLE, RED, GREY = (
    "#0B1F3A", "#1F6FEB", "#14B8A6", "#F5A623", "#7C5CFF", "#EF4444", "#64748B")
PALETTE = [BLUE, TEAL, AMBER, PURPLE, RED, GREY]


def _layout(fig, height=380, title=None):
    fig.update_layout(
        template="plotly_white", height=height, title=title,
        margin=dict(l=20, r=20, t=50 if title else 20, b=20),
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        transition=dict(duration=300),
    )
    return fig


def architecture_figure(layers=config.ARCH):
    gap, sp = 1.8, 0.6
    colors = [NAVY, BLUE, BLUE, AMBER, PURPLE, PURPLE, TEAL]
    names = ["Input", "Encoder 1", "Encoder 2", "Bottleneck", "Decoder 1", "Decoder 2", "Output"]
    subs = ["17 features", "Dense 12 · ReLU", "Dense 8 · ReLU", "Dense 5 · ReLU",
            "Dense 8 · ReLU", "Dense 12 · ReLU", "Dense 17 · Linear"]
    coords = [(np.full(n, i * gap), (np.arange(n) - (n - 1) / 2) * sp) for i, n in enumerate(layers)]
    ymin = -(max(layers) - 1) / 2 * sp
    ymax = -ymin
    fig = go.Figure()
    fig.add_vrect(x0=-0.6, x1=3 * gap, fillcolor="rgba(31,111,235,0.05)", line_width=0)
    fig.add_vrect(x0=3 * gap, x1=6 * gap + 0.6, fillcolor="rgba(124,92,255,0.05)", line_width=0)
    for i in range(len(layers) - 1):
        x0, y0 = coords[i]
        x1, y1 = coords[i + 1]
        ex, ey = [], []
        for a in range(len(x0)):
            for b in range(len(x1)):
                ex += [x0[a], x1[b], None]
                ey += [y0[a], y1[b], None]
        col = "rgba(31,111,235,0.12)" if i < 3 else "rgba(124,92,255,0.12)"
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=col, width=1),
                                 hoverinfo="skip", showlegend=False))
    for i, (x, y) in enumerate(coords):
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="markers", showlegend=False,
            marker=dict(size=15 if layers[i] > 10 else 22, color=colors[i],
                        line=dict(color="white", width=1.5)),
            hovertemplate=f"{names[i]}<br>{subs[i]}<extra></extra>"))
        fig.add_annotation(x=i * gap, y=ymin - 1.0, showarrow=False,
                           text=f"<b>{names[i]}</b><br>{subs[i]}", font=dict(size=11, color=NAVY))
    fig.add_annotation(x=1.5 * gap, y=ymax + 0.9, showarrow=False,
                       text="<b>ENCODER</b>  (compresses 17 → 5)", font=dict(size=14, color=BLUE))
    fig.add_annotation(x=4.5 * gap, y=ymax + 0.9, showarrow=False,
                       text="<b>DECODER</b>  (reconstructs 5 → 17)", font=dict(size=14, color=PURPLE))
    fig.add_annotation(x=3 * gap, y=ymax + 0.2, showarrow=False,
                       text="5 latent features", font=dict(size=11, color=AMBER))
    fig.update_xaxes(visible=False, range=[-0.8, 6 * gap + 0.8])
    fig.update_yaxes(visible=False, range=[ymin - 2.0, ymax + 1.5])
    return _layout(fig, height=520)


def loss_curve(history):
    ep = list(range(1, len(history["loss"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ep, y=history["loss"], name="Training loss", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=ep, y=history["val_loss"], name="Validation loss", line=dict(color=AMBER, width=3)))
    fig.update_xaxes(title="Epoch")
    fig.update_yaxes(title="MSE loss")
    fig.update_layout(legend=dict(orientation="h", y=1.12))
    return _layout(fig, 360)


def missing_bar(missing):
    s = pd.Series(missing).sort_values(ascending=True)
    fig = px.bar(x=s.values, y=s.index, orientation="h", color_discrete_sequence=[AMBER])
    fig.update_xaxes(title="Missing values")
    fig.update_yaxes(title="")
    return _layout(fig, 460)


def compare_hist(before, after, feature):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=before, marker_color=BLUE, nbinsx=50, name="Before"))
    fig.add_trace(go.Histogram(x=after, marker_color=TEAL, nbinsx=50, name="After"))
    fig.update_layout(barmode="overlay")
    fig.update_traces(opacity=0.65)
    fig.update_xaxes(title=feature.replace("_", " ").title() + " (value)")
    fig.update_yaxes(title="Number of customers")
    return _layout(fig, 320, feature)


def single_hist(values, feature):
    fig = px.histogram(x=values, nbins=50, color_discrete_sequence=[BLUE])
    fig.update_xaxes(title=feature.replace("_", " ").title() + " (value)")
    fig.update_yaxes(title="Number of customers")
    return _layout(fig, 340)


def corr_heatmap(df):
    c = df.corr(numeric_only=True)
    fig = px.imshow(c, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_xaxes(title="Feature")
    fig.update_yaxes(title="Feature")
    fig.update_layout(coloraxis_colorbar=dict(title="Correlation"))
    return _layout(fig, 560)


def cluster_bar(counts, names):
    df = pd.DataFrame({"Segment": [names[k] for k in counts.index], "Customers": counts.values})
    fig = px.bar(df, x="Segment", y="Customers", color="Segment", text="Customers",
                 color_discrete_sequence=PALETTE)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Customer segment")
    fig.update_yaxes(title="Number of customers")
    return _layout(fig, 380, "Customers per segment")


def cluster_pie(counts, names):
    df = pd.DataFrame({"Segment": [names[k] for k in counts.index], "Customers": counts.values})
    fig = px.pie(df, names="Segment", values="Customers", hole=0.5, color_discrete_sequence=PALETTE)
    return _layout(fig, 380, "Segment share (%)")


def scatter_segments(xy, labels, names, xlabel, ylabel):
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1],
                       "Segment": [names[int(k)] for k in labels]})
    order = sorted(df["Segment"].unique())
    fig = px.scatter(df, x="x", y="y", color="Segment", opacity=0.65,
                     category_orders={"Segment": order}, color_discrete_sequence=PALETTE)
    fig.update_traces(marker=dict(size=5))
    fig.update_xaxes(title=xlabel)
    fig.update_yaxes(title=ylabel)
    return _layout(fig, 520)


def recon_hist(errors):
    fig = px.histogram(x=errors, nbins=60, color_discrete_sequence=[PURPLE])
    fig.update_xaxes(title="Reconstruction error (MSE per customer, test set)")
    fig.update_yaxes(title="Customers")
    return _layout(fig, 340)


def per_feature_bar(mse_dict):
    s = pd.Series(mse_dict).sort_values()
    fig = px.bar(x=s.values, y=s.index, orientation="h", color_discrete_sequence=[BLUE])
    fig.update_xaxes(title="Test MSE")
    fig.update_yaxes(title="")
    return _layout(fig, 480)


def silhouette_bar(per_cluster, names):
    df = pd.DataFrame({"Segment": [names[k] for k in per_cluster.index], "Silhouette": per_cluster.values})
    fig = px.bar(df, x="Segment", y="Silhouette", color="Segment", color_discrete_sequence=PALETTE,
                 text=df["Silhouette"].round(3))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Customer segment")
    fig.update_yaxes(title="Average silhouette score")
    return _layout(fig, 340, "Average silhouette per segment")


def recon_compare(original, recon, features):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=features, y=original, name="Original (scaled input)", marker_color=BLUE))
    fig.add_trace(go.Bar(x=features, y=recon, name="Reconstructed by decoder", marker_color=PURPLE))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(tickangle=-45, title="Feature")
    fig.update_yaxes(title="Standardised value")
    return _layout(fig, 420)


def latent_bar(z):
    labels = [f"Latent_{i + 1}" for i in range(len(z))]
    fig = px.bar(x=labels, y=z, color_discrete_sequence=[AMBER])
    fig.update_xaxes(title="Latent feature")
    fig.update_yaxes(title="Encoded value")
    return _layout(fig, 300, "5 encoded (latent) features")


def distance_bar(distances, names):
    labels = [names[i] for i in range(len(distances))]
    fig = px.bar(x=labels, y=distances, color_discrete_sequence=[TEAL])
    fig.update_xaxes(title="Customer segment")
    fig.update_yaxes(title="Distance to centroid")
    return _layout(fig, 300, "Distance to each cluster centre (smaller = closer)")


def live_loss(loss, val_loss):
    ep = list(range(1, len(loss) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ep, y=loss, name="Training loss", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=ep, y=val_loss, name="Validation loss", line=dict(color=AMBER, width=3)))
    fig.update_layout(legend=dict(orientation="h", y=1.15))
    fig.update_xaxes(title="Epoch")
    fig.update_yaxes(title="MSE")
    return _layout(fig, 300)


def segment_avg_bars(df, names, features=("BALANCE", "PURCHASES", "PAYMENTS", "CASH_ADVANCE")):
    """Average balance / purchases / payments / cash advance for each segment."""
    g = df.groupby("Cluster")[list(features)].mean()
    long = g.reset_index().melt(id_vars="Cluster", var_name="Feature", value_name="Average")
    long["Segment"] = long["Cluster"].map(names)
    fig = px.bar(long, x="Segment", y="Average", color="Segment", facet_col="Feature",
                 color_discrete_sequence=PALETTE)
    fig.update_yaxes(matches=None, showticklabels=True, title_text="")
    fig.update_yaxes(title_text="Average amount", col=1)
    fig.update_xaxes(showticklabels=False, title_text="Customer segment")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].replace("_", " ").title()))
    return _layout(fig, 400, "Average behaviour of each segment")


def customer_vs_segment(z_customer, z_segment, segment_name):
    """Customer compared with its segment, both measured against the all-customer average."""
    feats = [f.replace("_", " ").title() for f in z_customer.index]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=feats, y=z_customer.values, name="This customer", marker_color=BLUE))
    fig.add_trace(go.Bar(x=feats, y=z_segment.values, name=f"Segment average", marker_color=AMBER))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(tickangle=-45, title="Feature")
    fig.update_yaxes(title="Standard deviations from average customer")
    return _layout(fig, 440, f"Customer vs {segment_name}")


def batch_scatter(train_xy, batch_xy, labels, names):
    """Uploaded customers (coloured by segment) drawn over the training customers (grey)."""
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=train_xy[:, 0], y=train_xy[:, 1], mode="markers", name="Training customers",
                               marker=dict(size=4, color="rgba(148,163,184,0.35)")))
    labels = np.asarray(labels)
    for k in sorted(set(labels.tolist())):
        m = labels == k
        fig.add_trace(go.Scattergl(x=batch_xy[m, 0], y=batch_xy[m, 1], mode="markers", name=names[int(k)],
                                   marker=dict(size=8, color=PALETTE[int(k) % len(PALETTE)],
                                               line=dict(color="white", width=0.5))))
    fig.update_xaxes(title="Projection axis 1 (of the 5 latent features)")
    fig.update_yaxes(title="Projection axis 2 (of the 5 latent features)")
    return _layout(fig, 480, "Uploaded customers placed among the training customers")


def batch_error_hist(errors):
    fig = px.histogram(x=errors, nbins=40, color_discrete_sequence=[PURPLE])
    fig.update_xaxes(title="Reconstruction error (MSE per customer)")
    fig.update_yaxes(title="Number of customers")
    return _layout(fig, 340, "How typical are the uploaded customers?")
