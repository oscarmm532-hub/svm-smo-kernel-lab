import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from datasets import generate_classification_data, make_decision_grid
from svm_smo import SMOSVM

st.set_page_config(
    page_title="SVM (SMO) & Kernel Lab",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Support Vector Machine: SMO Solver & Kernel Trick Lab")
st.markdown(
    "From-scratch **Support Vector Machine (SVM)** trained with **Sequential Minimal Optimization"
    " (SMO)** built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**,"
    " visualizing maximum-margin boundaries, **support vectors**, and Lagrange multipliers"
    " ($\\alpha_i$)."
)

with st.sidebar:
  st.header("SVM & Kernel Controls")
  dataset_name = st.selectbox(
      "2D Dataset",
      ["Moons", "Concentric Circles", "XOR / Checkerboard", "Linearly Separable"],
      index=0,
  )
  kernel = st.selectbox("Kernel Function", ["RBF", "Polynomial", "Linear"], index=0)
  C = st.slider("Regularization (C)", 0.1, 15.0, 2.0, 0.1)
  gamma = st.slider("Kernel γ (RBF / Poly)", 0.1, 5.0, 1.4, 0.1)
  degree = st.slider("Polynomial Degree (d)", 2, 6, 3, 1)
  n_samples = st.slider("Samples (N)", 80, 240, 140, 10)
  noise = st.slider("Noise Level", 0.05, 0.45, 0.16, 0.01)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

X, y = generate_classification_data(
    name=dataset_name,
    n_samples=n_samples,
    noise=noise,
    seed=int(seed),
)

model = SMOSVM(
    C=C,
    kernel=kernel,
    gamma=gamma,
    degree=degree,
    tol=1e-3,
    max_passes=25,
    seed=int(seed),
)
model.fit(X, y)

preds = model.predict(X)
acc = float(np.mean(preds == y) * 100.0)
n_sv = int(len(model.support_idx)) if model.support_idx is not None else 0
n_bound = int(np.sum((model.alphas >= C - 1e-4))) if model.alphas is not None else 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Training Accuracy", f"{acc:.1f}%")
m2.metric("Support Vectors", f"{n_sv} / {n_samples}", delta=f"{(n_sv / n_samples) * 100:.1f}% of data")
m3.metric("Bound SVs (α = C)", f"{n_bound}")
m4.metric("SMO Runtime", f"{model.runtime_ms:.1f} ms", delta=f"{model.n_updates} pair updates")

col_plot, col_alpha = st.columns([1.22, 1.0])

with col_plot:
  st.subheader("1. Decision Boundary, Margins (f = ±1) & Support Vectors")
  xx, yy, grid = make_decision_grid(X, pad=0.65, res=105)
  Z = model.decision_function(grid).reshape(xx.shape)

  fig1, ax1 = plt.subplots(figsize=(6.7, 4.9), dpi=120)
  ax1.contourf(xx, yy, Z, levels=25, cmap="RdBu", alpha=0.28, vmin=-2.0, vmax=2.0)
  ax1.contour(xx, yy, Z, levels=[-1.0, 0.0, 1.0], colors=["#dc2626", "#111827", "#2563eb"], linestyles=["--", "-", "--"], linewidths=[1.3, 2.2, 1.3])

  neg = y < 0
  pos = y > 0
  ax1.scatter(X[neg, 0], X[neg, 1], color="#dc2626", s=30, alpha=0.85, edgecolor="#ffffff", linewidth=0.5, label="Class -1")
  ax1.scatter(X[pos, 0], X[pos, 1], color="#2563eb", s=30, alpha=0.85, edgecolor="#ffffff", linewidth=0.5, label="Class +1")

  if model.support_idx is not None and len(model.support_idx) > 0:
    sv = X[model.support_idx]
    ax1.scatter(sv[:, 0], sv[:, 1], s=105, facecolors="none", edgecolors="#111827", linewidths=1.5, label="Support Vectors")

  ax1.set_xlabel("x₁")
  ax1.set_ylabel("x₂")
  ax1.set_title(f"{dataset_name} — {kernel} Kernel (C={C}, γ={gamma})", fontsize=10.0, fontweight="bold")
  ax1.legend(fontsize=7.6, loc="upper right")
  ax1.grid(True, linestyle="--", alpha=0.28)
  fig1.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.12)
  st.pyplot(fig1)
  plt.close(fig1)

with col_alpha:
  st.subheader("2. Dual Lagrange Multipliers (αᵢ)")
  fig2, ax2 = plt.subplots(figsize=(5.7, 4.9), dpi=120)
  alphas = model.alphas if model.alphas is not None else np.zeros(n_samples)
  sorted_idx = np.argsort(alphas)[::-1]
  top_k = min(35, n_samples)
  top_alphas = alphas[sorted_idx[:top_k]]
  colors = ["#f59e0b" if a >= C - 1e-4 else "#2563eb" for a in top_alphas]

  ax2.bar(np.arange(top_k), top_alphas, color=colors, width=0.82)
  ax2.axhline(C, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Box Constraint C={C}")
  ax2.set_xlabel("Top-35 Samples (Sorted by αᵢ)")
  ax2.set_ylabel("Lagrange Multiplier αᵢ")
  ax2.set_title("Sparsity of Dual Solution (αᵢ > 0 ⇒ Support Vector)", fontsize=9.8, fontweight="bold")
  ax2.legend(fontsize=8.0, loc="upper right")
  ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.12)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Dual Solution Summary")
summary_df = pd.DataFrame([{
    "Dataset": dataset_name,
    "Kernel": f"{kernel}" + (f" (d={degree})" if kernel == "Polynomial" else ""),
    "C": C,
    "Bias b": round(model.b, 4),
    "Support Vectors": f"{n_sv} ({(n_sv / n_samples) * 100:.1f}%)",
    "Accuracy (%)": round(acc, 2),
    "SMO Pair Updates": model.n_updates,
}])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
