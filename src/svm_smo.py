import time
import numpy as np


def compute_kernel_matrix(
    X1: np.ndarray,
    X2: np.ndarray,
    kernel: str = "RBF",
    gamma: float = 1.2,
    degree: int = 3,
    coef0: float = 1.0,
) -> np.ndarray:
  """Calcula la matriz de Gram K(X1, X2) para kernels Linear, RBF o Polynomial."""
  if kernel == "Linear":
    return X1 @ X2.T
  if kernel == "Polynomial":
    return (gamma * (X1 @ X2.T) + coef0) ** degree
  # RBF (Gaussiano) por defecto
  sq_1 = np.sum(X1**2, axis=1, keepdims=True)
  sq_2 = np.sum(X2**2, axis=1, keepdims=True).T
  dist_sq = np.maximum(sq_1 + sq_2 - 2.0 * (X1 @ X2.T), 0.0)
  return np.exp(-gamma * dist_sq)


class SMOSVM:
  """Support Vector Machine binaria entrenada mediante SMO simplificado (Platt)."""

  def __init__(
      self,
      C: float = 1.5,
      kernel: str = "RBF",
      gamma: float = 1.2,
      degree: int = 3,
      coef0: float = 1.0,
      tol: float = 1e-3,
      max_passes: int = 25,
      seed: int = 42,
  ):
    self.C = float(C)
    self.kernel = kernel
    self.gamma = float(gamma)
    self.degree = int(degree)
    self.coef0 = float(coef0)
    self.tol = float(tol)
    self.max_passes = int(max_passes)
    self.seed = int(seed)

    self.alphas: np.ndarray | None = None
    self.b: float = 0.0
    self.X_train: np.ndarray | None = None
    self.y_train: np.ndarray | None = None
    self.support_idx: np.ndarray | None = None
    self.runtime_ms: float = 0.0
    self.n_updates: int = 0
    self.passes_run: int = 0

  def fit(self, X: np.ndarray, y: np.ndarray) -> "SMOSVM":
    """Resuelve el problema dual cuadrático con etiquetas y en {-1, +1}."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(self.seed)
    n = len(X)
    y_f = np.asarray(y, dtype=float)

    K = compute_kernel_matrix(
        X, X, kernel=self.kernel, gamma=self.gamma, degree=self.degree, coef0=self.coef0
    )
    alphas = np.zeros(n, dtype=float)
    b = 0.0
    passes = 0
    updates = 0

    while passes < self.max_passes:
      num_changed = 0
      # Error cache E_i = f(x_i) - y_i
      f_all = (alphas * y_f) @ K + b
      for i in range(n):
        E_i = f_all[i] - y_f[i]
        violates_kkt = (
            (y_f[i] * E_i < -self.tol and alphas[i] < self.C)
            or (y_f[i] * E_i > self.tol and alphas[i] > 0.0)
        )
        if not violates_kkt:
          continue

        # Elegir índice j != i al azar (SMO simplificado)
        j = int(rng.integers(0, n - 1))
        if j >= i:
          j += 1
        E_j = f_all[j] - y_f[j]

        alpha_i_old = alphas[i]
        alpha_j_old = alphas[j]

        # Límites de recorte [L, H]
        if y_f[i] != y_f[j]:
          L = max(0.0, alphas[j] - alphas[i])
          H = min(self.C, self.C + alphas[j] - alphas[i])
        else:
          L = max(0.0, alphas[i] + alphas[j] - self.C)
          H = min(self.C, alphas[i] + alphas[j])

        if abs(L - H) < 1e-12:
          continue

        eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
        if eta >= -1e-12:
          continue

        # Actualización analítica de alpha_j y recorte
        alpha_j_new = np.clip(alpha_j_old - y_f[j] * (E_i - E_j) / eta, L, H)
        if abs(alpha_j_new - alpha_j_old) < 1e-5:
          continue

        # Actualización de alpha_i
        alpha_i_new = alpha_i_old + y_f[i] * y_f[j] * (alpha_j_old - alpha_j_new)

        # Actualización del sesgo b
        b1 = (
            b
            - E_i
            - y_f[i] * (alpha_i_new - alpha_i_old) * K[i, i]
            - y_f[j] * (alpha_j_new - alpha_j_old) * K[i, j]
        )
        b2 = (
            b
            - E_j
            - y_f[i] * (alpha_i_new - alpha_i_old) * K[i, j]
            - y_f[j] * (alpha_j_new - alpha_j_old) * K[j, j]
        )

        if 0.0 < alpha_i_new < self.C:
          b_new = b1
        elif 0.0 < alpha_j_new < self.C:
          b_new = b2
        else:
          b_new = 0.5 * (b1 + b2)

        di = y_f[i] * (alpha_i_new - alpha_i_old)
        dj = y_f[j] * (alpha_j_new - alpha_j_old)
        f_all += di * K[i] + dj * K[j] + (b_new - b)

        alphas[i] = alpha_i_new
        alphas[j] = alpha_j_new
        b = float(b_new)
        num_changed += 1
        updates += 1

      if num_changed == 0:
        passes += 1
      else:
        passes = 0

    self.alphas = alphas
    self.b = b
    self.X_train = X.copy()
    self.y_train = y_f.copy()
    self.support_idx = np.where(alphas > 1e-5)[0]
    self.n_updates = updates
    self.passes_run = passes
    self.runtime_ms = float((time.perf_counter() - t0) * 1000.0)
    return self

  def decision_function(self, X: np.ndarray) -> np.ndarray:
    """Evalúa f(x) = sum(alpha_i * y_i * K(x_i, x)) + b usando solo vectores de soporte."""
    assert self.alphas is not None and self.X_train is not None and self.y_train is not None
    if self.support_idx is None or len(self.support_idx) == 0:
      return np.full(len(X), self.b, dtype=float)
    sv_X = self.X_train[self.support_idx]
    sv_coef = self.alphas[self.support_idx] * self.y_train[self.support_idx]
    K = compute_kernel_matrix(
        X, sv_X, kernel=self.kernel, gamma=self.gamma, degree=self.degree, coef0=self.coef0
    )
    return K @ sv_coef + self.b

  def predict(self, X: np.ndarray) -> np.ndarray:
    """Predice etiquetas en {-1, +1}."""
    return np.where(self.decision_function(X) >= 0.0, 1.0, -1.0)
