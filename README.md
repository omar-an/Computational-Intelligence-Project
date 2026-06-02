# Computational Intelligence Project
## Clustering-Based Customer Segmentation using CI/EC Algorithms

A university project implementing and comparing six Computational Intelligence
algorithms for customer segmentation on the Mall Customer Dataset.

---

## Algorithms Implemented
- Genetic Algorithm (GA)
- Particle Swarm Optimisation (PSO)
- Differential Evolution (DE)
- Harmony Search (HS)
- Imperialist Competitive Algorithm (ICA)
- Ant Colony Optimisation — MMAS variant (ACO)
- K-Means (Baseline)

---

## Dataset
Mall Customer Segmentation Dataset — 200 customers, features: Age,
Annual Income, Spending Score.
Source: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

---

## Project Structure
Computational_Intelligence_Project/
├── data/                        # Dataset
├── notebooks/                   # One notebook per algorithm
│   ├── 01_KMeans_Baseline.ipynb
│   ├── 02_Genetic_Algorithm.ipynb
│   ├── 03_Particle_Swarm_Optimization.ipynb
│   ├── 04_Differential_Evolution.ipynb
│   ├── 05_Harmony_Search.ipynb
│   ├── 06_Ant_Colony_Optimization.ipynb
│   ├── 07_Imperialist_Competitive_Algorithm.ipynb
│   └── 08_Final_Comparison.ipynb
├── results/
│   ├── figures/                 # All plots and visualisations
│   └── experiment_logs/         # JSON results and CSV summaries
├── utils.py                     # Shared functions
├── seeds.py                     # Fixed seeds for reproducibility
├── app.py                       # Streamlit UI
└── README.md

---

## How to Run

**Install dependencies:**
```bash
pip install numpy pandas matplotlib scikit-learn streamlit
```

**Run the interactive UI:**
```bash
python -m streamlit run app.py
```

**Run notebooks:**
Open any notebook in the `notebooks/` folder in VS Code or Jupyter
and run all cells top to bottom.

---

## Key Results

| Algorithm | Best SSE | Silhouette | Std Dev (30 runs) |
|-----------|----------|------------|-------------------|
| K-Means   | 3.5832   | 0.5586     | 0.9209            |
| GA        | 3.5832   | 0.5595     | 0.0002            |
| PSO       | 3.5831   | 0.5595     | 0.0564            |
| DE        | 3.9555   | 0.5600     | 0.2194            |
| HS        | 3.5873   | 0.5602     | 0.3910            |
| ICA       | 3.5890   | 0.5602     | 0.0288            |
| ACO       | 3.5831   | 0.5595     | 0.0000            |

---

## Development Platform
- Python 3.x
- Libraries: NumPy, Pandas, Matplotlib, Scikit-learn, Streamlit
- IDE: Visual Studio Code
