"""Train the customer segmentation model and generate all project artifacts.

Run from the project root:  uv run python train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from segments import (
    FEATURES,
    N_CLUSTERS,
    RANDOM_STATE,
    SEGMENT_INFO,
    load_and_clean,
    name_segments,
)

BASE = Path(__file__).parent
DATA = BASE / "data" / "customer_segmentation.csv"
MODELS = BASE / "models"
ASSETS = BASE / "assets"


def plot_choosing_k(x_scaled):
    ks = list(range(2, 9))
    wcss, scores = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(x_scaled)
        wcss.append(km.inertia_)
        scores.append(silhouette_score(x_scaled, km.labels_))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ks, wcss, marker="o")
    axes[0].set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="WCSS")
    axes[1].plot(ks, scores, marker="o", color="tab:green")
    axes[1].set(title="Silhouette score", xlabel="Number of clusters (k)", ylabel="Score")
    fig.tight_layout()
    fig.savefig(ASSETS / "choosing_k.png", dpi=150)
    plt.close(fig)
    return dict(zip(ks, [round(s, 3) for s in scores]))


def main():
    MODELS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)

    df = load_and_clean(DATA)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[FEATURES])

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    df["Cluster"] = kmeans.fit_predict(x_scaled)

    profile = df.groupby("Cluster")[FEATURES].mean()
    names = name_segments(profile)
    df["Segment"] = df["Cluster"].map(names)

    silhouette = round(silhouette_score(x_scaled, df["Cluster"]), 3)
    k_scores = plot_choosing_k(x_scaled)

    # Segment summary used by the app and the README.
    counts = df["Cluster"].value_counts()
    spend_share = df.groupby("Cluster")["Total_Spending"].sum() / df["Total_Spending"].sum()
    info = {
        "n_customers": int(len(df)),
        "silhouette": silhouette,
        "silhouette_by_k": k_scores,
        "features": FEATURES,
        "clusters": {},
    }
    for cluster, name in names.items():
        info["clusters"][str(cluster)] = {
            "name": name,
            **SEGMENT_INFO[name],
            "customers": int(counts[cluster]),
            "customer_share_pct": round(counts[cluster] / len(df) * 100, 1),
            "spend_share_pct": round(spend_share[cluster] * 100, 1),
            "profile": {f: round(float(profile.loc[cluster, f]), 1) for f in FEATURES},
        }

    joblib.dump(kmeans, MODELS / "kmeans_model.pkl")
    joblib.dump(scaler, MODELS / "scaler.pkl")
    (MODELS / "segment_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # Charts for the README.
    order = (
        df.groupby("Segment")["Total_Spending"].mean().sort_values(ascending=False).index
    )
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(x_scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        x=coords[:, 0], y=coords[:, 1], hue=df["Segment"], hue_order=order,
        palette="Set2", s=18, ax=ax,
    )
    ax.set(title="Customer segments (PCA projection)", xlabel="PCA1", ylabel="PCA2")
    ax.legend(title="Segment", loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(ASSETS / "pca_segments.png", dpi=150)
    plt.close(fig)

    share = (
        pd.DataFrame(
            {
                "Share of customers": counts / len(df) * 100,
                "Share of spending": spend_share * 100,
            }
        )
        .rename(index=names)
        .loc[order]
    )
    ax = share.plot(kind="barh", figsize=(8, 5), color=["#8da0cb", "#fc8d62"])
    ax.invert_yaxis()
    ax.set(title="Share of customers vs share of spending (%)", xlabel="Percent", ylabel="")
    plt.tight_layout()
    plt.savefig(ASSETS / "customers_vs_spending.png", dpi=150)
    plt.close()

    print(f"Customers after cleaning: {len(df)}")
    print(f"Silhouette (k={N_CLUSTERS}): {silhouette}")
    print("Silhouette by k:", k_scores)
    summary = pd.DataFrame(
        {
            "Segment": [info["clusters"][str(c)]["name"] for c in sorted(names)],
            "Customers": [info["clusters"][str(c)]["customers"] for c in sorted(names)],
            "Customers_%": [info["clusters"][str(c)]["customer_share_pct"] for c in sorted(names)],
            "Spending_%": [info["clusters"][str(c)]["spend_share_pct"] for c in sorted(names)],
        }
    )
    print(summary.to_string(index=False))
    print("Saved models/, assets/ and models/segment_info.json")


if __name__ == "__main__":
    main()
