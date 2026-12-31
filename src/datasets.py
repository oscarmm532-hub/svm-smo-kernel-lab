import numpy as np


def generate_classification_data(
    name: str = "Moons",
    n_samples: int = 150,
    noise: float = 0.16,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  """Genera datasets 2D binarios con etiquetas en {-1, +1}."""
  rng = np.random.default_rng(seed)
  n_half = n_samples // 2
  n_rest = n_samples - n_half

  if name == "Concentric Circles":
    t1 = rng.uniform(0.0, 2.0 * np.pi, n_half)
    r1 = 0.85 + rng.normal(0.0, noise * 0.65, n_half)
    X1 = np.column_stack([r1 * np.cos(t1), r1 * np.sin(t1)])

    t2 = rng.uniform(0.0, 2.0 * np.pi, n_rest)
    r2 = 2.05 + rng.normal(0.0, noise * 0.75, n_rest)
    X2 = np.column_stack([r2 * np.cos(t2), r2 * np.sin(t2)])

  elif name == "XOR / Checkerboard":
    q = max(n_samples // 4, 1)
    c1 = rng.normal([1.15, 1.15], 0.35 + noise, size=(q, 2))
    c2 = rng.normal([-1.15, -1.15], 0.35 + noise, size=(q, 2))
    c3 = rng.normal([-1.15, 1.15], 0.35 + noise, size=(q, 2))
    c4 = rng.normal([1.15, -1.15], 0.35 + noise, size=(n_samples - 3 * q, 2))
    X1 = np.vstack([c1, c2])
    X2 = np.vstack([c3, c4])

  elif name == "Linearly Separable":
    X1 = rng.normal([-1.25, -0.9], 0.55 + noise, size=(n_half, 2))
    X2 = rng.normal([1.25, 0.9], 0.55 + noise, size=(n_rest, 2))

  else:  # "Moons"
    t1 = np.linspace(0.0, np.pi, n_half)
    X1 = np.column_stack([np.cos(t1), np.sin(t1)]) + rng.normal(0.0, noise, (n_half, 2))

    t2 = np.linspace(0.0, np.pi, n_rest)
    X2 = np.column_stack([1.0 - np.cos(t2), 0.35 - np.sin(t2)]) + rng.normal(0.0, noise, (n_rest, 2))
    X1[:, 0] -= 0.5
    X2[:, 0] -= 0.5
    X1[:, 1] -= 0.15
    X2[:, 1] -= 0.15

  X = np.vstack([X1, X2])
  y = np.concatenate([np.full(len(X1), -1.0), np.full(len(X2), 1.0)])
  perm = rng.permutation(len(X))
  return X[perm], y[perm]


def make_decision_grid(
    X: np.ndarray,
    pad: float = 0.7,
    res: int = 110,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Construye la malla 2D para graficar frontera de decisión y márgenes."""
  xmin, xmax = float(X[:, 0].min() - pad), float(X[:, 0].max() + pad)
  ymin, ymax = float(X[:, 1].min() - pad), float(X[:, 1].max() + pad)
  xs = np.linspace(xmin, xmax, res)
  ys = np.linspace(ymin, ymax, res)
  xx, yy = np.meshgrid(xs, ys)
  grid = np.column_stack([xx.ravel(), yy.ravel()])
  return xx, yy, grid
