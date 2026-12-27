"""BW-NUCLEAR-PRISM (OP-22B): Nuclear/Fusion Residual Anchoring & One-Sided Conformal Safety.

Core OP-22B architecture:
  1. Low-fidelity analytical nuclear/plasma prior y_coarse(x)
  2. Dimensionless nuclear/plasma invariants + strictly test-blind finite-difference coarse sensitivity gradients
  3. Smooth Lipschitz-bounded standardized feature transform (5.0 * tanh(z / 5.0)) + low-variance pruning
  4. Inside-fold 5-fold OOF Kennedy-O'Hagan log-ratio residual stacking across 6 diverse learners:
       [ARD-GPR, Iso-GPR, LightGBM, CatBoost, Ridge, Const-Prior]
     with variance-normalized SLSQP simplex optimization (ftol=1e-12)
  5. One-sided studentized split-conformal safety enclosure strictly calibrated on disjoint N_cal=40
     for both upper-critical (F_r peaking, kinetics power surge, shield exit dose, divertor ELM temp)
     and lower-critical (PWR fuel-pin DNBR margin, Tokamak Grad-Shafranov q_95 kink-disruption margin)
     safety bounds at target >= 90% coverage.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import warnings
from typing import Callable, Dict, Tuple

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

LEARNER_NAMES = ["ARD-GPR", "Iso-GPR", "LightGBM", "CatBoost", "Ridge", "Const-Prior"]


def compute_coarse_gradients(
    X: np.ndarray,
    coarse_fn: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    rel_step: float = 1e-3,
) -> np.ndarray:
    """Strictly test-blind point-wise log-sensitivity gradients d log(y_coarse) / d x_j."""
    n, d = X.shape
    grads = np.zeros((n, d), dtype=float)
    for i in range(n):
        x0 = X[i]
        for j in range(d):
            h = max(abs(float(x0[j])) * rel_step, 1e-4)
            xp = x0.copy()
            xm = x0.copy()
            xp[j] += h
            xm[j] -= h
            yp, _ = coarse_fn(xp)
            ym, _ = coarse_fn(xm)
            grads[i, j] = (np.log(max(yp, 1e-12)) - np.log(max(ym, 1e-12))) / (2.0 * h)
    return grads


class _SafeFeaturePipe:
    """Standardize + prune near-constant features + smooth Lipschitz OOD guard."""

    def __init__(self) -> None:
        self.keep_mask: np.ndarray | None = None
        self.scaler = StandardScaler()

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        std = np.std(X, axis=0)
        self.keep_mask = std > 1e-2
        if not np.any(self.keep_mask):
            self.keep_mask = np.ones(X.shape[1], dtype=bool)
        Xs = self.scaler.fit_transform(X[:, self.keep_mask])
        return 5.0 * np.tanh(Xs / 5.0)

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.keep_mask is not None
        Xs = self.scaler.transform(X[:, self.keep_mask])
        return 5.0 * np.tanh(Xs / 5.0)


def _fit_single_learner(kind: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int):
    d = X_tr.shape[1]
    if kind == "ARD-GPR":
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3), nu=2.5
        ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-7, 1.0))
        m = GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=0, random_state=seed)
        m.fit(X_tr, y_tr)
        return m
    if kind == "Iso-GPR":
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=2.5
        ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-7, 1.0))
        m = GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=0, random_state=seed)
        m.fit(X_tr, y_tr)
        return m
    if kind == "LightGBM":
        m = LGBMRegressor(
            n_estimators=140,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=8,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        m.fit(X_tr, y_tr)
        return m
    if kind == "CatBoost":
        m = CatBoostRegressor(
            iterations=240,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            random_seed=seed,
            allow_writing_files=False,
            thread_count=1,
            verbose=0,
        )
        m.fit(X_tr, y_tr)
        return m
    if kind == "Ridge":
        m = RidgeCV(alphas=np.logspace(-4, 3, 25))
        m.fit(X_tr, y_tr)
        return m
    if kind == "Const-Prior":
        return float(np.mean(y_tr))
    raise ValueError(f"Unknown learner: {kind}")


def _predict_single_learner(kind: str, model, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if kind in ("ARD-GPR", "Iso-GPR"):
        mu, sd = model.predict(X, return_std=True)
        return np.asarray(mu, dtype=float), np.asarray(sd, dtype=float)
    if kind == "Const-Prior":
        return np.full(X.shape[0], float(model), dtype=float), np.zeros(X.shape[0], dtype=float)
    return np.asarray(model.predict(X), dtype=float), np.zeros(X.shape[0], dtype=float)


def _optimize_simplex_weights(oof_preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    n_models = oof_preds.shape[1]
    var_y = max(float(np.var(y_true)), 1e-8)

    def obj(w: np.ndarray) -> float:
        pred = oof_preds @ w
        mse_norm = float(np.mean((y_true - pred) ** 2)) / var_y
        return mse_norm + 1e-4 * float(np.sum(w * w))

    w0 = np.full(n_models, 1.0 / n_models, dtype=float)
    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(float(np.sum(w)), 1e-12)


def calibrate_one_sided_conformal(
    y_cal: np.ndarray,
    y_pred_cal: np.ndarray,
    scale_cal: np.ndarray,
    y_pred_test: np.ndarray,
    scale_test: np.ndarray,
    critical: str,
    alpha: float = 0.10,
) -> Tuple[np.ndarray, float]:
    """One-sided studentized split-conformal nuclear/fusion safety enclosure in physical ratio space."""
    n_cal = len(y_cal)
    yp_c = np.maximum(y_pred_cal, 1e-15)
    yp_t = np.maximum(y_pred_test, 1e-15)
    s_c = np.clip(scale_cal, 0.75, 2.25)
    s_t = np.clip(scale_test, 0.75, 2.25)

    if critical == "upper":
        raw_r = y_cal / yp_c - 1.0
    else:
        raw_r = yp_c / np.maximum(y_cal, 1e-15) - 1.0

    scores = np.maximum(raw_r, 0.85 * np.abs(raw_r)) / s_c
    level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q = float(np.quantile(scores, level, method="higher"))
    q = max(0.0, q)

    if critical == "upper":
        y_safe = yp_t * (1.0 + q * s_t)
    else:
        y_safe = yp_t / (1.0 + q * s_t)
    return y_safe, q


class BWNuclearPrismModel:
    """OP-22B Nuclear & Fusion Residual-Anchored Stacking + Studentized Split-Conformal Engine."""

    def __init__(self, use_physics_anchor: bool = True, use_conformal: bool = True, seed: int = 42) -> None:
        self.use_physics_anchor = use_physics_anchor
        self.use_conformal = use_conformal
        self.seed = seed
        self.pipe = _SafeFeaturePipe()
        self.models: Dict[str, object] = {}
        self.weights: np.ndarray = np.full(len(LEARNER_NAMES), 1.0 / len(LEARNER_NAMES))
        self.oof_spread_med: float = 1.0
        self.conformal_q: float = 0.0
        self.critical: str = "upper"

    def _build_features(self, X: np.ndarray, inv: np.ndarray | None, grads: np.ndarray | None) -> np.ndarray:
        if self.use_physics_anchor and inv is not None and grads is not None:
            return np.hstack([X, inv, grads])
        return np.asarray(X, dtype=float)

    def fit_and_predict(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        yc_tr: np.ndarray,
        inv_tr: np.ndarray,
        g_tr: np.ndarray,
        X_ca: np.ndarray,
        y_ca: np.ndarray,
        yc_ca: np.ndarray,
        inv_ca: np.ndarray,
        g_ca: np.ndarray,
        X_te: np.ndarray,
        yc_te: np.ndarray,
        inv_te: np.ndarray,
        g_te: np.ndarray,
        critical: str,
        alpha: float = 0.10,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
        self.critical = critical
        F_tr = self.pipe.fit_transform(self._build_features(X_tr, inv_tr, g_tr))
        F_ca = self.pipe.transform(self._build_features(X_ca, inv_ca, g_ca))
        F_te = self.pipe.transform(self._build_features(X_te, inv_te, g_te))

        if self.use_physics_anchor:
            target_tr = np.log(np.maximum(y_tr, 1e-15)) - np.log(np.maximum(yc_tr, 1e-15))
        else:
            target_tr = np.log(np.maximum(y_tr, 1e-15))

        kf = KFold(n_splits=5, shuffle=True, random_state=self.seed)
        n_tr = len(y_tr)
        oof = np.zeros((n_tr, len(LEARNER_NAMES)), dtype=float)
        oof_gpr_sd = np.zeros(n_tr, dtype=float)

        for fold, (i_fit, i_val) in enumerate(kf.split(F_tr)):
            for m_idx, kind in enumerate(LEARNER_NAMES):
                mdl = _fit_single_learner(kind, F_tr[i_fit], target_tr[i_fit], seed=self.seed + 31 * fold + m_idx)
                pred_v, sd_v = _predict_single_learner(kind, mdl, F_tr[i_val])
                oof[i_val, m_idx] = pred_v
                if kind == "ARD-GPR":
                    oof_gpr_sd[i_val] = sd_v

        self.weights = _optimize_simplex_weights(oof, target_tr)

        oof_disagree = np.std(oof[:, :5], axis=1)
        oof_raw_s = np.sqrt(oof_disagree ** 2 + oof_gpr_sd ** 2)
        self.oof_spread_med = max(float(np.median(oof_raw_s)), 1e-4)

        self.models = {}
        preds_ca = np.zeros((len(X_ca), len(LEARNER_NAMES)), dtype=float)
        preds_te = np.zeros((len(X_te), len(LEARNER_NAMES)), dtype=float)
        sd_ca = np.zeros(len(X_ca), dtype=float)
        sd_te = np.zeros(len(X_te), dtype=float)

        for m_idx, kind in enumerate(LEARNER_NAMES):
            mdl = _fit_single_learner(kind, F_tr, target_tr, seed=self.seed + 100 + m_idx)
            self.models[kind] = mdl
            pc, sdc = _predict_single_learner(kind, mdl, F_ca)
            pt, sdt = _predict_single_learner(kind, mdl, F_te)
            preds_ca[:, m_idx] = pc
            preds_te[:, m_idx] = pt
            if kind == "ARD-GPR":
                sd_ca = sdc
                sd_te = sdt

        r_ca = preds_ca @ self.weights
        r_te = preds_te @ self.weights

        if self.use_physics_anchor:
            y_pred_ca = yc_ca * np.exp(np.clip(r_ca, -10.0, 10.0))
            y_pred_te = yc_te * np.exp(np.clip(r_te, -10.0, 10.0))
        else:
            y_pred_ca = np.exp(np.clip(r_ca, -20.0, 14.0))
            y_pred_te = np.exp(np.clip(r_te, -20.0, 14.0))

        s_ca = np.sqrt(np.std(preds_ca[:, :5], axis=1) ** 2 + sd_ca ** 2) / self.oof_spread_med
        s_te = np.sqrt(np.std(preds_te[:, :5], axis=1) ** 2 + sd_te ** 2) / self.oof_spread_med

        if self.use_conformal:
            y_safe_te, q = calibrate_one_sided_conformal(
                y_ca, y_pred_ca, s_ca, y_pred_te, s_te, critical=critical, alpha=alpha
            )
            self.conformal_q = q
        else:
            y_safe_te = y_pred_te.copy()
            self.conformal_q = 0.0

        meta = {
            "weights": {LEARNER_NAMES[i]: float(self.weights[i]) for i in range(len(LEARNER_NAMES))},
            "conformal_q": float(self.conformal_q),
        }
        return y_pred_te, y_safe_te, meta


def run_direct_baseline(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    yc_ca: np.ndarray,
    X_ca: np.ndarray,
    y_ca: np.ndarray,
    X_te: np.ndarray,
    yc_te: np.ndarray,
    critical: str,
    seed: int = 42,
    alpha: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train strong direct ML or coarse-only baseline + disjoint split-conformal calibration."""
    if model_name == "Coarse_Nuclear_Only":
        s_ca = np.ones(len(y_ca), dtype=float)
        s_te = np.ones(len(yc_te), dtype=float)
        y_safe, _ = calibrate_one_sided_conformal(y_ca, yc_ca, s_ca, yc_te, s_te, critical=critical, alpha=alpha)
        return yc_te.copy(), y_safe

    pipe = _SafeFeaturePipe()
    F_tr = pipe.fit_transform(X_tr)
    F_ca = pipe.transform(X_ca)
    F_te = pipe.transform(X_te)
    log_y = np.log(np.maximum(y_tr, 1e-15))

    if model_name == "GPR_Mat52":
        d = F_tr.shape[1]
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3), nu=2.5
        ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-7, 1.0))
        mdl = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=0, random_state=seed)
        mdl.fit(F_tr, log_y)
        mu_ca, sd_ca = mdl.predict(F_ca, return_std=True)
        mu_te, sd_te = mdl.predict(F_te, return_std=True)
        med_sd = max(float(np.median(sd_ca)), 1e-4)
        s_ca, s_te = sd_ca / med_sd, sd_te / med_sd
        yp_ca, yp_te = np.exp(np.clip(mu_ca, -20.0, 14.0)), np.exp(np.clip(mu_te, -20.0, 14.0))
    elif model_name == "LightGBM_Direct":
        mdl = LGBMRegressor(
            n_estimators=160,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=8,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        mdl.fit(F_tr, log_y)
        yp_ca = np.exp(np.clip(mdl.predict(F_ca), -20.0, 14.0))
        yp_te = np.exp(np.clip(mdl.predict(F_te), -20.0, 14.0))
        s_ca, s_te = np.ones(len(y_ca)), np.ones(len(X_te))
    elif model_name == "CatBoost_Direct":
        mdl = CatBoostRegressor(
            iterations=260,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            random_seed=seed,
            allow_writing_files=False,
            thread_count=1,
            verbose=0,
        )
        mdl.fit(F_tr, log_y)
        yp_ca = np.exp(np.clip(mdl.predict(F_ca), -20.0, 14.0))
        yp_te = np.exp(np.clip(mdl.predict(F_te), -20.0, 14.0))
        s_ca, s_te = np.ones(len(y_ca)), np.ones(len(X_te))
    elif model_name == "MLP_Direct":
        mdl = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            max_iter=700,
            early_stopping=False,
            random_state=seed,
        )
        mdl.fit(F_tr, log_y)
        yp_ca = np.exp(np.clip(mdl.predict(F_ca), -20.0, 14.0))
        yp_te = np.exp(np.clip(mdl.predict(F_te), -20.0, 14.0))
        s_ca, s_te = np.ones(len(y_ca)), np.ones(len(X_te))
    else:
        raise ValueError(f"Unknown baseline: {model_name}")

    y_safe, _ = calibrate_one_sided_conformal(y_ca, yp_ca, s_ca, yp_te, s_te, critical=critical, alpha=alpha)
    return yp_te, y_safe
