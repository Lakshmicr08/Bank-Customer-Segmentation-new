"""Cluster statistics and data-driven segment descriptions.

Every sentence is generated from the real cluster averages - nothing is invented.
"""
import pandas as pd

from . import config

PRETTY = {f: f.replace("_", " ").title() for f in config.FEATURES}

# Short wording used only to NAME a segment after its most distinctive feature.
PHRASES = {
    "BALANCE": "High-balance",
    "BALANCE_FREQUENCY": "Frequently-updated-balance",
    "PURCHASES": "Big-spender",
    "ONEOFF_PURCHASES": "One-off-purchase",
    "INSTALLMENTS_PURCHASES": "Installment-buying",
    "CASH_ADVANCE": "Cash-advance",
    "PURCHASES_FREQUENCY": "Frequent-purchase",
    "ONEOFF_PURCHASES_FREQUENCY": "Frequent one-off-purchase",
    "PURCHASES_INSTALLMENTS_FREQUENCY": "Frequent installment-purchase",
    "CASH_ADVANCE_FREQUENCY": "Frequent cash-advance",
    "CASH_ADVANCE_TRX": "Many cash-advance-transaction",
    "PURCHASES_TRX": "Many purchase-transaction",
    "CREDIT_LIMIT": "High-credit-limit",
    "PAYMENTS": "High-payment",
    "MINIMUM_PAYMENTS": "High minimum-payment",
    "PRC_FULL_PAYMENT": "Full-payment",
    "TENURE": "Long-tenure",
}
KEY_FEATURES = ["BALANCE", "PURCHASES", "PAYMENTS", "CASH_ADVANCE"]
Z_THRESHOLD = 0.25


def fmt(feature, value):
    if "FREQUENCY" in feature or feature == "PRC_FULL_PAYMENT":
        return f"{value:.2f}"
    if feature == "TENURE":
        return f"{value:.1f}"
    return f"{value:,.1f}"


def overall_stats(df):
    mean = df[config.FEATURES].mean()
    std = df[config.FEATURES].std(ddof=0).replace(0, 1.0)
    return mean, std


def cluster_profile(df_seg):
    """Customers, percentage and average of every feature per cluster."""
    g = df_seg.groupby("Cluster")[config.FEATURES].mean()
    counts = df_seg["Cluster"].value_counts().sort_index()
    g.insert(0, "Customers", counts)
    g.insert(1, "Percent", (counts / counts.sum() * 100).round(2))
    return g


def describe_segments(df_seg):
    """Return {cluster: {name, short, text, high, low}} built from real statistics."""
    mean, std = overall_stats(df_seg)
    total = len(df_seg)
    out = {}
    for k, grp in df_seg.groupby("Cluster"):
        k = int(k)
        cm = grp[config.FEATURES].mean()
        z = (cm - mean) / std
        ordered = z.sort_values(ascending=False)
        high = [f for f in ordered.index if z[f] >= Z_THRESHOLD][:3]
        low = [f for f in ordered.index[::-1] if z[f] <= -Z_THRESHOLD][:3]
        if high:
            short = PHRASES[high[0]]
        elif low:
            short = "Low-activity"
        else:
            short = "Average-profile"

        n = len(grp)
        core = "; ".join(f"{PRETTY[f].lower()} {fmt(f, cm[f])} (all customers: {fmt(f, mean[f])})"
                         for f in KEY_FEATURES)
        text = f"{n:,} customers ({n / total * 100:.1f}% of the dataset). Averages - {core}."
        if high:
            text += " Notably HIGHER than the average customer: " + ", ".join(
                f"{PRETTY[f].lower()} ({fmt(f, cm[f])} vs {fmt(f, mean[f])})" for f in high) + "."
        if low:
            text += " Notably LOWER than the average customer: " + ", ".join(
                f"{PRETTY[f].lower()} ({fmt(f, cm[f])} vs {fmt(f, mean[f])})" for f in low) + "."
        out[k] = {"name": f"Segment {k}: {short} customers", "short": short,
                  "text": text, "high": high, "low": low}
    return out


def customer_summary(values, mean, std, seg_means=None):
    """Plain-language comparison of ONE customer with all customers."""
    z = (values[config.FEATURES] - mean) / std
    lines = []
    up = z.sort_values(ascending=False)
    up = [f for f in up.index if z[f] >= 0.5][:3]
    down = [f for f in z.sort_values().index if z[f] <= -0.5][:3]
    for f in up:
        lines.append(f"{PRETTY[f]} is high: {fmt(f, values[f])} vs average {fmt(f, mean[f])}.")
    for f in down:
        lines.append(f"{PRETTY[f]} is low: {fmt(f, values[f])} vs average {fmt(f, mean[f])}.")
    if not lines:
        lines.append("This customer is close to the average customer on every feature.")
    return lines
