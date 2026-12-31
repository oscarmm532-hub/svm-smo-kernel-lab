# Support Vector Machine: SMO Solver & Kernel Trick Lab

A from-scratch **Support Vector Machine (SVM)** workstation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, trained via Platt's simplified **Sequential Minimal Optimization (SMO)** algorithm with **Linear**, **RBF**, and **Polynomial** kernels to visualize maximum-margin boundaries, **support vectors**, and sparse dual Lagrange multipliers ($\alpha_i$).

🚀 **Live Demo:** [Try the SVM (SMO) & Kernel Lab Here](https://oscar-svm-smo-kernel.streamlit.app/)

## Modular SVM (SMO) Architecture
```mermaid
flowchart LR
    A["2D Binary Dataset<br/>Moons • Circles • XOR • Linear"] --> B["Gram Kernel Matrix<br/>Linear • RBF • Polynomial"]
    B --> C["Simplified SMO Solver<br/>KKT Check • Pairwise (αᵢ, αⱼ)"]
    C --> D["Clip to [L, H] & Update b<br/>Error Cache Maintenance"]
    D --> E["Sparse Dual Solution<br/>Support Vectors • f(x) = ±1"]
```

## Project Structure
* `src/svm_smo.py` — Implements vectorized kernel matrix computation (`compute_kernel_matrix`) for **Linear**, **RBF**, and **Polynomial** kernels, and the **`SMOSVM`** classifier trained via simplified **SMO** with KKT violation checks, analytical pairwise $(\alpha_i, \alpha_j)$ clipping to $[L, H]$, bias $b$ updates, and support-vector-only inference.
* `src/datasets.py` — Generates four binary 2D datasets with labels in $\{-1, +1\}$ (`Moons`, `Concentric Circles`, `XOR / Checkerboard`, and `Linearly Separable`), plus a 2D mesh grid generator for decision contours.
* `app.py` — Interactive Streamlit workstation with controls for dataset, kernel, regularization ($C$), kernel bandwidth ($\gamma$), polynomial degree ($d$), sample count ($N$), and noise, plotting decision boundaries with margin bands ($f = \pm 1$), highlighted support vectors, top-35 Lagrange multipliers ($\alpha_i$), and a dual solution summary table.
* `requirements.txt` — Lightweight project dependencies (`numpy`, `pandas`, `matplotlib`, `streamlit`).

## Key Technical Highlights
* **Pure NumPy Dual Quadratic Solver:** Solves the soft-margin SVM dual problem directly via pairwise analytical updates without external QP libraries or `scikit-learn`.
* **Support-Vector Sparsity & Margin Analysis:** Highlights both free support vectors ($0 < \alpha_i < C$) and bound support vectors ($\alpha_i = C$) alongside the exact $f(x) = \pm 1$ margin bands.
* **Non-Linear Kernel Flexibility:** Switches live between **RBF**, **Polynomial**, and **Linear** kernels to demonstrate how kernel choice transforms separation on non-convex datasets.
<img width="935" height="400" alt="image" src="https://github.com/user-attachments/assets/ad99dd9c-3d62-4b23-8e47-4ff3d2d16fc0" />
