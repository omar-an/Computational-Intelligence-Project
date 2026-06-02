# Shared utility functions: data loading, fitness, metrics
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ─────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────

def load_data(filepath="data/Mall_Customers.csv"):
    df = pd.read_csv(filepath)

    # We use Annual Income and Spending Score as our 2 primary features
    # These two produce the clearest clusters and best 2D visualisations
    features = df[["Annual Income (k$)", "Spending Score (1-100)"]].values

    # Normalise to [0, 1] so no feature dominates due to scale differences
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    return features_scaled, scaler, df


# ─────────────────────────────────────────────
# 2. FITNESS FUNCTION — SSE (intra-cluster homogeneity)
# ─────────────────────────────────────────────

def compute_sse(centroids, data):
    """
    SSE = Sum of Squared Errors between each point and its nearest centroid.
    Lower SSE = tighter, more compact clusters (better solution).
    This is the fitness function used by ALL CI algorithms.
    """
    total_sse = 0.0
    for point in data:
        distances = np.linalg.norm(centroids - point, axis=1)  # distance to each centroid
        total_sse += np.min(distances) ** 2                    # squared distance to nearest
    return total_sse


def assign_clusters(centroids, data):
    """
    Assigns each data point to its nearest centroid.
    Returns an array of cluster labels (one per data point).
    """
    labels = []
    for point in data:
        distances = np.linalg.norm(centroids - point, axis=1)
        labels.append(np.argmin(distances))
    return np.array(labels)


# ─────────────────────────────────────────────
# 3. EVALUATION METRICS
# ─────────────────────────────────────────────

def evaluate_solution(centroids, data):
    """
    Computes all three evaluation metrics for a given set of centroids.
    These are the same metrics used across ALL algorithms for fair comparison.

    - SSE:             intra-cluster homogeneity (lower is better)
    - Silhouette:      both intra and inter-cluster quality (higher is better, max=1)
    - Davies-Bouldin:  ratio of within-cluster to between-cluster distances (lower is better)
    """
    labels = assign_clusters(centroids, data)

    sse = compute_sse(centroids, data)

    # Silhouette and Davies-Bouldin require at least 2 distinct clusters
    unique_labels = len(set(labels))
    if unique_labels < 2:
        silhouette = -1
        db_index = float("inf")
    else:
        silhouette = silhouette_score(data, labels)
        db_index = davies_bouldin_score(data, labels)

    return {
        "SSE": round(sse, 6),
        "Silhouette Score": round(silhouette, 6),
        "Davies-Bouldin Index": round(db_index, 6)
    }


# ─────────────────────────────────────────────
# 4. VISUALISATION
# ─────────────────────────────────────────────

def plot_clusters(centroids, data, title="Cluster Plot", ax=None):
    """
    Scatter plot of data points coloured by cluster assignment.
    Centroids are marked with a black X.
    """
    labels = assign_clusters(centroids, data)
    K = len(centroids)
    colors = cm.get_cmap("tab10", K)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 5))

    for k in range(K):
        cluster_points = data[labels == k]
        ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
                   color=colors(k), s=40, alpha=0.7, label=f"Cluster {k+1}")

    ax.scatter(centroids[:, 0], centroids[:, 1],
               c="black", marker="X", s=150, zorder=5, label="Centroids")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Annual Income (normalised)")
    ax.set_ylabel("Spending Score (normalised)")
    ax.legend(fontsize=8)

    if standalone:
        plt.tight_layout()
        plt.show()


def plot_convergence(history, title="Convergence Curve", ax=None):
    """
    Line plot of SSE over iterations/generations.
    history = list of best SSE values recorded each generation.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(history, color="steelblue", linewidth=2)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Generation / Iteration")
    ax.set_ylabel("SSE (Fitness)")

    if standalone:
        plt.tight_layout()
        plt.show()


def plot_side_by_side(centroids_a, centroids_b, data,
                      title_a="Algorithm A", title_b="Algorithm B"):
    """
    Plots two cluster solutions side by side for direct visual comparison.
    Used in the final comparison notebook.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_clusters(centroids_a, data, title=title_a, ax=axes[0])
    plot_clusters(centroids_b, data, title=title_b, ax=axes[1])
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
# 5. RESULTS REPORTING
# ─────────────────────────────────────────────

def print_metrics(metrics: dict, algorithm_name="Algorithm"):
    print(f"\n{'─'*40}")
    print(f"  Results — {algorithm_name}")
    print(f"{'─'*40}")
    for key, value in metrics.items():
        print(f"  {key:<25} {value}")
    print(f"{'─'*40}\n")


def summarise_runs(all_sse_values, algorithm_name="Algorithm"):
    """
    Given a list of SSE values from multiple runs,
    prints mean, std, min and max — used for 30-run experiments.
    """
    arr = np.array(all_sse_values)
    print(f"\n{'─'*40}")
    print(f"  30-Run Summary — {algorithm_name}")
    print(f"{'─'*40}")
    print(f"  Mean SSE:   {arr.mean():.6f}")
    print(f"  Std Dev:    {arr.std():.6f}")
    print(f"  Best (Min): {arr.min():.6f}")
    print(f"  Worst(Max): {arr.max():.6f}")
    print(f"{'─'*40}\n")
    
