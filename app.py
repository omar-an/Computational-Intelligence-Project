import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import json
import os
import sys

# ── Page config ──
st.set_page_config(
    page_title="CI Customer Segmentation",
    page_icon="🧠",
    layout="wide"
)

# ─────────────────────────────────────────────
# UTILITY FUNCTIONS (inline — no import needed)
# ─────────────────────────────────────────────

def load_data():
    import pandas as pd
    df       = pd.read_csv("data/Mall_Customers.csv")
    features = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
    scaler   = MinMaxScaler()
    return scaler.fit_transform(features)


def compute_sse(centroids, data):
    total = 0.0
    for point in data:
        dists  = np.linalg.norm(centroids - point, axis=1)
        total += np.min(dists) ** 2
    return total


def assign_clusters(centroids, data):
    return np.array([np.argmin(np.linalg.norm(centroids - p, axis=1)) for p in data])


def evaluate_solution(centroids, data):
    labels = assign_clusters(centroids, data)
    sse    = compute_sse(centroids, data)
    if len(set(labels)) < 2:
        return {"SSE": sse, "Silhouette Score": -1, "Davies-Bouldin Index": float("inf")}
    return {
        "SSE"                 : round(sse, 6),
        "Silhouette Score"    : round(silhouette_score(data, labels), 6),
        "Davies-Bouldin Index": round(davies_bouldin_score(data, labels), 6),
    }


def plot_clusters(centroids, data, title="", ax=None):
    labels = assign_clusters(centroids, data)
    K      = len(centroids)
    colors = cm.get_cmap("tab10", K)
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 5))
    for k in range(K):
        pts = data[labels == k]
        ax.scatter(pts[:, 0], pts[:, 1], color=colors(k), s=40, alpha=0.7,
                   label=f"Cluster {k+1}")
    ax.scatter(centroids[:, 0], centroids[:, 1],
               c="black", marker="X", s=150, zorder=5, label="Centroids")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Annual Income (normalised)")
    ax.set_ylabel("Spending Score (normalised)")
    ax.legend(fontsize=7)
    if standalone:
        plt.tight_layout()
    return ax


# ─────────────────────────────────────────────
# ALGORITHM IMPLEMENTATIONS
# ─────────────────────────────────────────────

def run_kmeans(data, K, seed=42):
    rng       = np.random.default_rng(seed)
    idx       = rng.choice(len(data), size=K, replace=False)
    centroids = data[idx].copy()
    history   = []
    for _ in range(300):
        labels        = assign_clusters(centroids, data)
        new_centroids = np.array([
            data[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
            for k in range(K)
        ])
        history.append(compute_sse(new_centroids, data))
        if np.linalg.norm(new_centroids - centroids) < 1e-4:
            break
        centroids = new_centroids
    return centroids, history


def run_ga(data, K, cfg, seed=42):
    D   = data.shape[1]
    rng = np.random.default_rng(seed)

    def init_pop():
        pop = []
        for _ in range(cfg["pop_size"]):
            if cfg["init"] == "smart":
                idx0   = rng.integers(0, len(data))
                chosen = [data[idx0]]
                for _ in range(1, K):
                    dists  = np.array([min(np.linalg.norm(p-c)**2 for c in chosen) for p in data])
                    probs  = dists / dists.sum()
                    chosen.append(data[rng.choice(len(data), p=probs)])
                pop.append(np.array(chosen).flatten())
            else:
                pop.append(data[rng.choice(len(data), size=K, replace=False)].flatten())
        return np.array(pop)

    def tournament(pop, fits):
        idx = rng.choice(len(pop), size=cfg["tourn_size"], replace=False)
        return pop[idx[np.argmin(fits[idx])]].copy()

    def crossover(p1, p2):
        if rng.random() > cfg["cx_rate"]: return p1.copy(), p2.copy()
        pts = sorted(rng.choice(range(1, len(p1)), size=2, replace=False))
        c1  = np.concatenate([p1[:pts[0]], p2[pts[0]:pts[1]], p1[pts[1]:]])
        c2  = np.concatenate([p2[:pts[0]], p1[pts[0]:pts[1]], p2[pts[1]:]])
        return c1, c2

    def mutate(c):
        m = c.copy()
        for i in range(len(m)):
            if rng.random() < cfg["mut_rate"]:
                m[i] = np.clip(m[i] + rng.normal(0, 0.05), 0, 1)
        return m

    pop     = init_pop()
    fits    = np.array([compute_sse(ind.reshape(K, D), data) for ind in pop])
    history = [float(fits.min())]

    for _ in range(cfg["generations"]):
        offspring, off_fits = [], []
        # make sure we always have an even-length index array
        perm     = rng.permutation(len(pop))
        if len(perm) % 2 != 0:
            perm = perm[:-1]

        for i in range(0, len(perm) - 1, 2):
            idx1 = perm[i]
            idx2 = perm[i + 1]

            p1     = tournament(pop, fits)
            p2     = tournament(pop, fits)
            o1, o2 = crossover(p1, p2)
            o1, o2 = mutate(o1), mutate(o2)
            f1     = compute_sse(o1.reshape(K, D), data)
            f2     = compute_sse(o2.reshape(K, D), data)

            d11 = np.linalg.norm(pop[idx1] - o1)
            d22 = np.linalg.norm(pop[idx2] - o2)
            d12 = np.linalg.norm(pop[idx1] - o2)
            d21 = np.linalg.norm(pop[idx2] - o1)

            if d11 + d22 <= d12 + d21:
                offspring += [o1 if f1 < fits[idx1] else pop[idx1],
                              o2 if f2 < fits[idx2] else pop[idx2]]
            else:
                offspring += [o2 if f2 < fits[idx1] else pop[idx1],
                              o1 if f1 < fits[idx2] else pop[idx2]]

            off_fits += [compute_sse(offspring[-2].reshape(K, D), data),
                         compute_sse(offspring[-1].reshape(K, D), data)]

        if len(offspring) == 0:
            continue

        pop     = np.array(offspring[:cfg["pop_size"]])
        fits    = np.array(off_fits[:cfg["pop_size"]])
        history.append(float(fits.min()))

    best = pop[np.argmin(fits)].reshape(K, D)
    return best, history


def run_pso(data, K, cfg, seed=42):
    D   = data.shape[1]
    rng = np.random.default_rng(seed)
    N, T, dim = cfg["n_particles"], cfg["iterations"], K * D
    pos  = np.array([data[rng.choice(len(data), size=K, replace=False)].flatten()
                     for _ in range(N)])
    vel  = rng.uniform(-0.2, 0.2, size=(N, dim))
    pb   = pos.copy()
    pbf  = np.array([compute_sse(p.reshape(K, D), data) for p in pb])
    gb   = pb[np.argmin(pbf)].copy()
    gbf  = pbf.min()
    history = [gbf]
    for t in range(T):
        w   = cfg["omega"] - (cfg["omega"] - 0.4) * (t / T)
        r1  = rng.uniform(0, 1, (N, dim))
        r2  = rng.uniform(0, 1, (N, dim))
        vel = np.clip(w*vel + cfg["c1"]*r1*(pb-pos) + cfg["c2"]*r2*(gb-pos), -0.2, 0.2)
        pos = np.clip(pos + vel, 0, 1)
        for i in range(N):
            f = compute_sse(pos[i].reshape(K, D), data)
            if f < pbf[i]: pb[i], pbf[i] = pos[i].copy(), f
            if f < gbf:    gb,    gbf     = pos[i].copy(), f
        history.append(gbf)
    return gb.reshape(K, D), history


def run_de(data, K, cfg, seed=42):
    D   = data.shape[1]
    rng = np.random.default_rng(seed)
    NP, DIM = cfg["NP"], K * D
    pop  = np.array([data[rng.choice(len(data), size=K, replace=False)].flatten()
                     for _ in range(NP)])
    fits = np.array([compute_sse(ind.reshape(K, D), data) for ind in pop])
    history = [float(fits.min())]
    for _ in range(cfg["generations"]):
        for i in range(NP):
            cands     = [j for j in range(NP) if j != i]
            r1,r2,r3  = rng.choice(cands, size=3, replace=False)
            mutant    = np.clip(pop[r1] + cfg["F"]*(pop[r2]-pop[r3]), 0, 1)
            rnbr      = rng.integers(0, DIM)
            trial     = np.where((rng.random(DIM) <= cfg["CR"]) |
                                 (np.arange(DIM) == rnbr), mutant, pop[i])
            tf = compute_sse(trial.reshape(K, D), data)
            if tf <= fits[i]: pop[i], fits[i] = trial, tf
        history.append(float(fits.min()))
    return pop[np.argmin(fits)].reshape(K, D), history


def run_hs(data, K, cfg, seed=42):
    D   = data.shape[1]
    rng = np.random.default_rng(seed)
    DIM = K * D
    HM  = np.array([data[rng.choice(len(data), size=K, replace=False)].flatten()
                    for _ in range(cfg["HMS"])])
    HMf = np.array([compute_sse(h.reshape(K, D), data) for h in HM])
    history = [float(HMf.min())]
    for it in range(cfg["max_iter"]):
        xnew = np.empty(DIM)
        for j in range(DIM):
            if rng.random() < cfg["HMCR"]:
                xnew[j] = HM[rng.integers(0, cfg["HMS"]), j]
                if rng.random() < cfg["PAR"]:
                    xnew[j] = np.clip(xnew[j] + cfg["bw"]*(rng.random()-0.5), 0, 1)
            else:
                xnew[j] = rng.uniform(0, 1)
        nf  = compute_sse(xnew.reshape(K, D), data)
        wi  = np.argmax(HMf)
        if nf < HMf[wi]: HM[wi], HMf[wi] = xnew, nf
        if it % 10 == 0: history.append(float(HMf.min()))
    return HM[np.argmin(HMf)].reshape(K, D), history


def run_ica(data, K, cfg, seed=42):
    D   = data.shape[1]
    rng = np.random.default_rng(seed)
    DIM = K * D
    countries = np.array([data[rng.choice(len(data), size=K, replace=False)].flatten()
                          for _ in range(cfg["N"])])
    costs     = np.array([compute_sse(c.reshape(K, D), data) for c in countries])
    si        = np.argsort(costs)
    countries, costs = countries[si], costs[si]
    Nimp = cfg["Nimp"]
    imps, ic = countries[:Nimp].copy(), costs[:Nimp].copy()
    cols, cc = list(countries[Nimp:].copy()), list(costs[Nimp:].copy())
    pw = ic.max() - ic
    if pw.sum() == 0: pw = np.ones(Nimp)
    pw /= pw.sum()
    ec = [[] for _ in range(Nimp)]
    ef = [[] for _ in range(Nimp)]
    for idx, emp in enumerate(rng.choice(Nimp, size=len(cols), p=pw)):
        ec[emp].append(cols[idx]); ef[emp].append(cc[idx])
    history = [float(ic.min())]
    for _ in range(cfg["max_iter"]):
        for e in range(Nimp):
            if not ec[e]: continue
            nc, nf = [], []
            for idx, col in enumerate(ec[e]):
                d     = imps[e] - col
                theta = rng.uniform(-np.pi/4, np.pi/4)
                new   = np.clip(col + cfg["beta"]*d + np.tan(theta)*rng.standard_normal(DIM), 0, 1)
                if rng.random() < cfg["p_rev"]:
                    new = np.clip(data[rng.choice(len(data), K, replace=False)].flatten()
                                  + rng.normal(0, 0.05, DIM), 0, 1)
                nfc = compute_sse(new.reshape(K, D), data)
                if nfc < ic[e]: imps[e], ic[e] = new.copy(), nfc; new = col.copy(); nfc = compute_sse(col.reshape(K,D),data)
                nc.append(new); nf.append(nfc)
            ec[e], ef[e] = nc, nf
        tc  = np.array([ic[e] + cfg["zeta"]*(np.mean(ef[e]) if ef[e] else 0) for e in range(Nimp)])
        we  = np.argmax(tc)
        if ec[we]:
            wi  = np.argmax(ef[we])
            lc, lf = ec[we].pop(wi), ef[we].pop(wi)
            se  = np.argmin(tc)
            ec[se].append(lc); ef[se].append(lf)
        act = [e for e in range(Nimp) if ec[e]]
        if len(act) < Nimp:
            imps, ic = imps[act], ic[act]
            ec, ef   = [ec[e] for e in act], [ef[e] for e in act]
            Nimp     = len(act)
        history.append(float(ic.min()))
    return imps[np.argmin(ic)].reshape(K, D), history


def run_aco(data, K, cfg, seed=42):
    rng = np.random.default_rng(seed)
    N   = len(data)
    ph  = np.full((N, K), cfg["tau_max"])
    bsse, bcents, blabs = float("inf"), None, None
    history = []
    for _ in range(cfg["iterations"]):
        al, af, ac = [], [], []
        for _ in range(cfg["n_ants"]):
            pn   = ph / (ph.sum(axis=1, keepdims=True) + 1e-10)
            cent = np.array([(pn[:, k:k+1]*data).sum(0)/(pn[:,k].sum()+1e-10) for k in range(K)])
            labs = np.zeros(N, dtype=int)
            for i in range(N):
                d    = np.array([np.linalg.norm(data[i]-cent[k]) for k in range(K)])
                eta  = 1.0 / (d + 1e-10)
                sc   = (ph[i]**cfg["alpha"]) * (eta**cfg["beta"])
                sc   = sc / sc.sum() if sc.sum() > 0 else np.ones(K)/K
                labs[i] = rng.choice(K, p=sc)
            cent = np.array([data[labs==k].mean(0) if np.any(labs==k)
                             else data[rng.integers(N)] for k in range(K)])
            sse  = compute_sse(cent, data)
            al.append(labs); af.append(sse); ac.append(cent)
        bi = np.argmin(af)
        if af[bi] < bsse: bsse, bcents, blabs = af[bi], ac[bi], al[bi]
        ph *= (1 - cfg["rho"])
        dep = cfg["Q"] / (bsse + 1e-10)
        for i in range(N): ph[i, blabs[i]] += dep
        ph[:] = np.clip(ph, cfg["tau_min"], cfg["tau_max"])
        history.append(bsse)
    return bcents, history


# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────

st.title("🧠 CI-Based Customer Segmentation")
st.markdown("**Computational Intelligence Project** — Mall Customer Dataset")
st.markdown("---")

data = load_data()
K    = st.sidebar.slider("Number of Clusters (K)", 2, 10, 5)

# ── Algorithm selector ──
algo = st.sidebar.selectbox("Select Algorithm", [
    "Genetic Algorithm (GA)",
    "Particle Swarm Optimisation (PSO)",
    "Differential Evolution (DE)",
    "Harmony Search (HS)",
    "Imperialist Competitive Algorithm (ICA)",
    "Ant Colony Optimisation (ACO)"
])

st.sidebar.markdown("---")
st.sidebar.markdown("### Algorithm Parameters")

# ── Parameter controls per algorithm ──
if algo == "Genetic Algorithm (GA)":
    pop_size    = st.sidebar.slider("Population Size",    10, 200, 50)
    generations = st.sidebar.slider("Generations",        10, 500, 100)
    mut_rate    = st.sidebar.slider("Mutation Rate",      0.01, 0.5, 0.05)
    cx_rate     = st.sidebar.slider("Crossover Rate",     0.1,  1.0, 0.8)
    tourn_size  = st.sidebar.slider("Tournament Size",    2,    10,  5)
    init_method = st.sidebar.selectbox("Initialisation", ["smart", "random"])
    cfg = {"pop_size": pop_size, "generations": generations,
           "mut_rate": mut_rate, "cx_rate": cx_rate,
           "tourn_size": tourn_size, "init": init_method}

elif algo == "Particle Swarm Optimisation (PSO)":
    n_particles = st.sidebar.slider("Number of Particles", 10, 200, 100)
    iterations  = st.sidebar.slider("Iterations",          10, 500, 100)
    omega       = st.sidebar.slider("Inertia Weight (ω)",  0.1, 1.0, 0.9)
    c1          = st.sidebar.slider("Cognitive (c1)",      0.5, 3.0, 2.0)
    c2          = st.sidebar.slider("Social (c2)",         0.5, 3.0, 2.0)
    cfg = {"n_particles": n_particles, "iterations": iterations,
           "omega": omega, "c1": c1, "c2": c2}

elif algo == "Differential Evolution (DE)":
    NP          = st.sidebar.slider("Population Size (NP)", 10, 100, 20)
    generations = st.sidebar.slider("Generations",          10, 500, 100)
    F           = st.sidebar.slider("Scaling Factor (F)",   0.1, 2.0, 0.4)
    CR          = st.sidebar.slider("Crossover Rate (CR)",  0.0, 1.0, 0.3)
    cfg = {"NP": NP, "generations": generations, "F": F, "CR": CR}

elif algo == "Harmony Search (HS)":
    HMS      = st.sidebar.slider("Memory Size (HMS)",  5,   50,   10)
    HMCR     = st.sidebar.slider("HMCR",               0.5, 1.0,  0.95)
    PAR      = st.sidebar.slider("PAR",                0.0, 1.0,  0.1)
    bw       = st.sidebar.slider("Bandwidth (bw)",     0.001, 0.5, 0.01)
    max_iter = st.sidebar.slider("Max Iterations",     100, 2000, 1000)
    cfg = {"HMS": HMS, "HMCR": HMCR, "PAR": PAR, "bw": bw, "max_iter": max_iter}

elif algo == "Imperialist Competitive Algorithm (ICA)":
    N        = st.sidebar.slider("Total Countries (N)",    10,  100, 50)
    Nimp     = st.sidebar.slider("Imperialists (Nimp)",    2,   15,  5)
    beta     = st.sidebar.slider("Assimilation (β)",       0.1, 3.0, 1.0)
    p_rev    = st.sidebar.slider("Revolution Rate",        0.0, 0.5, 0.3)
    zeta     = st.sidebar.slider("Zeta (ζ)",               0.0, 1.0, 0.1)
    max_iter = st.sidebar.slider("Max Iterations",         10,  500, 100)
    cfg = {"N": N, "Nimp": Nimp, "beta": beta,
           "p_rev": p_rev, "zeta": zeta, "max_iter": max_iter}

elif algo == "Ant Colony Optimisation (ACO)":
    n_ants    = st.sidebar.slider("Number of Ants",       5,   100, 50)
    iterations= st.sidebar.slider("Iterations",           10,  500, 100)
    alpha     = st.sidebar.slider("Pheromone Imp. (α)",   0.1, 3.0, 0.5)
    beta_aco  = st.sidebar.slider("Heuristic Imp. (β)",   0.1, 5.0, 3.0)
    rho       = st.sidebar.slider("Evaporation (ρ)",      0.01,0.9, 0.5)
    variant   = st.sidebar.selectbox("ACO Variant", ["MMAS","AS","EAS","ASrank"])
    cfg = {"n_ants": n_ants, "iterations": iterations, "alpha": alpha,
           "beta": beta_aco, "rho": rho, "Q": 1.0, "variant": variant,
           "tau_min": 0.01, "tau_max": 2.0, "p_best": 0.05, "e": 5, "w": 6}

st.sidebar.markdown("---")
seed = st.sidebar.number_input("Random Seed", value=42, step=1)
run  = st.sidebar.button("▶ Run Algorithm", use_container_width=True)

# ── Tabs ──
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Cluster Plot",
    "📈 Metrics",
    "📉 Convergence",
    "🏆 Compare All"
])

if run:
    with st.spinner("Running algorithm..."):

        # Run selected algorithm
        if algo == "Genetic Algorithm (GA)":
            cents, history = run_ga(data, K, cfg, seed)
        elif algo == "Particle Swarm Optimisation (PSO)":
            cents, history = run_pso(data, K, cfg, seed)
        elif algo == "Differential Evolution (DE)":
            cents, history = run_de(data, K, cfg, seed)
        elif algo == "Harmony Search (HS)":
            cents, history = run_hs(data, K, cfg, seed)
        elif algo == "Imperialist Competitive Algorithm (ICA)":
            cents, history = run_ica(data, K, cfg, seed)
        elif algo == "Ant Colony Optimisation (ACO)":
            cents, history = run_aco(data, K, cfg, seed)

        # Always run K-Means for comparison
        km_cents, km_history = run_kmeans(data, K, seed)

        metrics    = evaluate_solution(cents, data)
        km_metrics = evaluate_solution(km_cents, data)

        # ── Tab 1: Cluster Plots ──
        with tab1:
            st.subheader("Cluster Visualisation")
            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(6, 5))
                plot_clusters(cents, data,
                              title=f"{algo}\nSSE={metrics['SSE']:.4f}", ax=ax)
                st.pyplot(fig)
                plt.close()
            with col2:
                fig, ax = plt.subplots(figsize=(6, 5))
                plot_clusters(km_cents, data,
                              title=f"K-Means (Baseline)\nSSE={km_metrics['SSE']:.4f}",
                              ax=ax)
                st.pyplot(fig)
                plt.close()

        # ── Tab 2: Metrics ──
        with tab2:
            st.subheader("Evaluation Metrics")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"### {algo}")
                st.metric("SSE",
                          f"{metrics['SSE']:.6f}",
                          delta=f"{metrics['SSE'] - km_metrics['SSE']:.6f} vs K-Means",
                          delta_color="inverse")
                st.metric("Silhouette Score",
                          f"{metrics['Silhouette Score']:.6f}",
                          delta=f"{metrics['Silhouette Score'] - km_metrics['Silhouette Score']:.6f} vs K-Means")
                st.metric("Davies-Bouldin Index",
                          f"{metrics['Davies-Bouldin Index']:.6f}",
                          delta=f"{metrics['Davies-Bouldin Index'] - km_metrics['Davies-Bouldin Index']:.6f} vs K-Means",
                          delta_color="inverse")
            with col2:
                st.markdown("### K-Means (Baseline)")
                st.metric("SSE",               f"{km_metrics['SSE']:.6f}")
                st.metric("Silhouette Score",  f"{km_metrics['Silhouette Score']:.6f}")
                st.metric("Davies-Bouldin Index", f"{km_metrics['Davies-Bouldin Index']:.6f}")

        # ── Tab 3: Convergence ──
        with tab3:
            st.subheader("Convergence Curve")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(history, color="steelblue", linewidth=2, label=algo)
            ax.set_title("Convergence — Best SSE over Iterations",
                         fontsize=13, fontweight="bold")
            ax.set_xlabel("Iteration / Generation")
            ax.set_ylabel("Best SSE")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # ── Tab 4: Compare All ──
        with tab4:
            st.subheader("Full Algorithm Comparison")
            log_dir = "results/experiment_logs"
            files   = {
                "K-Means"  : "kmeans_results.json",
                "GA"       : "ga_results.json",
                "PSO"      : "pso_results.json",
                "DE"       : "de_results.json",
                "HS"       : "hs_results.json",
                "ICA"      : "ica_results.json",
                "ACO"      : "aco_results.json",
            }

            names, best_sses, mean_sses, std_devs = [], [], [], []
            for name, fname in files.items():
                path = os.path.join(log_dir, fname)
                if os.path.exists(path):
                    with open(path) as f:
                        r = json.load(f)
                    names.append(name)
                    best_sses.append(r["best_sse"])
                    mean_sses.append(r["mean_sse"])
                    std_devs.append(r["std_sse"])

            colors = ["#2196F3","#4CAF50","#FF9800",
                      "#F44336","#9C27B0","#00BCD4","#FF5722"]

            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(8, 5))
                bars = ax.bar(names, best_sses, color=colors[:len(names)],
                              edgecolor="black")
                ax.set_title("Best SSE per Algorithm", fontweight="bold")
                ax.set_ylabel("SSE")
                ax.tick_params(axis="x", rotation=30)
                for bar, val in zip(bars, best_sses):
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.005,
                            f"{val:.4f}", ha="center", fontsize=8, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with col2:
                fig, ax = plt.subplots(figsize=(8, 5))
                bars = ax.bar(names, std_devs, color=colors[:len(names)],
                              edgecolor="black")
                ax.set_title("Consistency (Std Dev over 30 Runs)", fontweight="bold")
                ax.set_ylabel("Std Dev of SSE")
                ax.tick_params(axis="x", rotation=30)
                for bar, val in zip(bars, std_devs):
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.0005,
                            f"{val:.4f}", ha="center", fontsize=8, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

else:
    with tab1:
        st.info("👈 Set your parameters in the sidebar and click **▶ Run Algorithm** to start.")
    with tab2:
        st.info("👈 Run an algorithm first to see metrics.")
    with tab3:
        st.info("👈 Run an algorithm first to see the convergence curve.")
    with tab4:
        st.info("👈 Run an algorithm first to load the full comparison.")
