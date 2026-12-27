"""Deterministic disjoint Train/Cal/Test dataset generator for BW-NUCLEAR-PRISM.

Generates strictly disjoint:
  - N_train = 90
  - N_cal   = 40
  - N_test  = 60
per discipline across all 6 conservation-law nuclear, radiation & fusion engineering disciplines:
  - 1,140 exact high-fidelity solves total
  - 360 unseen test cases/model x 8 models = 2,880 evaluations
  - 240 disjoint conformal calibration cases
  - 0 duplicate inputs across splits (SHA-256 verified)
  - 100% live conservation-law check (< 1e-8) on every single generated case
  - SHA-256 pinned manifest in data/manifest_nuclear_sha256.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import qmc

from nuclear_physics import DISCIPLINES

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

N_TRAIN = 90
N_CAL = 40
N_TEST = 60
N_TOTAL = N_TRAIN + N_CAL + N_TEST


def _sample_discipline_inputs(name: str, n_samples: int, seed: int) -> np.ndarray:
    """Latin-Hypercube sample strictly physical design points for discipline `name`."""
    n_dim = len(DISCIPLINES[name]["features"])
    sampler = qmc.LatinHypercube(d=n_dim, seed=seed)
    u = sampler.random(n=n_samples)

    if name == "Core2G_Reflected_Peaking":
        lo = np.array([95.0, 12.0, 2.2, 50.0, 0.85, 0.75])
        hi = np.array([195.0, 42.0, 4.9, 1450.0, 1.48, 1.40])
        return lo + u * (hi - lo)

    if name == "Kinetics6G_XeDoppler_Surge":
        lo = np.array([0.45, 0.12, 12.0, 1.6, 0.12, 0.50])
        hi = np.array([1.18, 1.25, 45.0, 4.8, 0.55, 2.20])
        return lo + u * (hi - lo)

    if name == "FuelPin_Subchannel_DNBR":
        lo = np.array([125.0, 2400.0, 545.0, 14.0, -0.55, 11.8])
        hi = np.array([168.0, 4400.0, 582.0, 32.0, 0.65, 14.0])
        return lo + u * (hi - lo)

    if name == "ShieldSN_MultiLayer_Dose":
        lo = np.array([1.5, 2.5, 4.0, 6.0, 0.25, 0.40])
        hi = np.array([6.5, 9.5, 15.0, 22.0, 0.90, 2.50])
        return lo + u * (hi - lo)

    if name == "Tokamak_GradShafranov_q95":
        lo = np.array([3.5, 0.95, 1.15, 0.05, 3.2, 5.5, 0.25])
        hi = np.array([7.5, 2.20, 1.85, 0.45, 7.2, 16.0, 1.45])
        X = lo + u * (hi - lo)
        # Enforce physical inverse aspect ratio a/R0 in [0.22, 0.42]
        X[:, 1] = np.clip(X[:, 1], 0.22 * X[:, 0], 0.42 * X[:, 0])
        return X

    if name == "Divertor_ELM_PeakTemp":
        lo = np.array([65.0, 0.6, 380.0, 3.0, 8.0, 0.9])
        hi = np.array([340.0, 3.8, 780.0, 12.0, 45.0, 2.8])
        return lo + u * (hi - lo)

    raise ValueError(f"Unknown discipline: {name}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_all_datasets(master_seed: int = 20261228) -> Dict[str, dict]:
    """Generate and persist all 6 nuclear & fusion datasets with SHA-256 manifest."""
    t_start = time.perf_counter()
    npz_payload: Dict[str, np.ndarray] = {}
    manifest: Dict[str, dict] = {
        "schema_version": "bw-nuclear-prism-v1",
        "master_seed": master_seed,
        "splits": {"train": N_TRAIN, "cal": N_CAL, "test": N_TEST},
        "disciplines": {},
    }

    for d_idx, (name, spec) in enumerate(DISCIPLINES.items()):
        t0 = time.perf_counter()
        X_tr = _sample_discipline_inputs(name, N_TRAIN, seed=master_seed + 100 * d_idx + 1)
        X_ca = _sample_discipline_inputs(name, N_CAL, seed=master_seed + 100 * d_idx + 2)
        X_te = _sample_discipline_inputs(name, N_TEST, seed=master_seed + 100 * d_idx + 3)

        def _row_hashes(arr: np.ndarray) -> set:
            return {hashlib.sha256(np.round(r, 10).tobytes()).hexdigest() for r in arr}

        h_tr, h_ca, h_te = _row_hashes(X_tr), _row_hashes(X_ca), _row_hashes(X_te)
        assert len(h_tr & h_ca) == 0 and len(h_tr & h_te) == 0 and len(h_ca & h_te) == 0, f"Overlap in {name}!"

        X_all = np.vstack([X_tr, X_ca, X_te])
        y_hf = np.empty(N_TOTAL, dtype=float)
        y_coarse = np.empty(N_TOTAL, dtype=float)
        cons_errs = np.empty(N_TOTAL, dtype=float)
        inv_list: List[np.ndarray] = []

        hf_fn = spec["hf"]
        coarse_fn = spec["coarse"]
        for i in range(N_TOTAL):
            yi, cerr, _ = hf_fn(X_all[i])
            yc, inv = coarse_fn(X_all[i])
            if not (np.isfinite(yi) and yi > 0.0 and np.isfinite(yc) and yc > 0.0):
                raise RuntimeError(f"Non-finite or non-positive output in {name} idx={i}: y={yi}, yc={yc}")
            if cerr >= 1e-8:
                raise RuntimeError(f"Conservation gate failed in {name} idx={i}: cons_err={cerr:.3e}")
            y_hf[i] = yi
            y_coarse[i] = yc
            cons_errs[i] = cerr
            inv_list.append(inv)

        inv_all = np.vstack(inv_list)
        i1 = N_TRAIN
        i2 = N_TRAIN + N_CAL

        npz_payload[f"{name}__X_train"] = X_all[:i1]
        npz_payload[f"{name}__y_train"] = y_hf[:i1]
        npz_payload[f"{name}__yc_train"] = y_coarse[:i1]
        npz_payload[f"{name}__inv_train"] = inv_all[:i1]

        npz_payload[f"{name}__X_cal"] = X_all[i1:i2]
        npz_payload[f"{name}__y_cal"] = y_hf[i1:i2]
        npz_payload[f"{name}__yc_cal"] = y_coarse[i1:i2]
        npz_payload[f"{name}__inv_cal"] = inv_all[i1:i2]

        npz_payload[f"{name}__X_test"] = X_all[i2:]
        npz_payload[f"{name}__y_test"] = y_hf[i2:]
        npz_payload[f"{name}__yc_test"] = y_coarse[i2:]
        npz_payload[f"{name}__inv_test"] = inv_all[i2:]
        npz_payload[f"{name}__cons_errs"] = cons_errs

        coarse_mape = float(np.mean(np.abs(y_coarse[i2:] - y_hf[i2:]) / np.maximum(np.abs(y_hf[i2:]), 1e-12)) * 100.0)
        elapsed = time.perf_counter() - t0
        manifest["disciplines"][name] = {
            "critical": spec["critical"],
            "unit": spec["unit"],
            "n_features": int(X_all.shape[1]),
            "n_train": N_TRAIN,
            "n_cal": N_CAL,
            "n_test": N_TEST,
            "y_test_min": float(np.min(y_hf[i2:])),
            "y_test_max": float(np.max(y_hf[i2:])),
            "y_test_std": float(np.std(y_hf[i2:])),
            "coarse_test_mape_pct": coarse_mape,
            "max_conservation_err": float(np.max(cons_errs)),
            "median_conservation_err": float(np.median(cons_errs)),
            "gen_seconds": float(elapsed),
        }
        print(
            f"  [{d_idx + 1}/6] {name:30s} | N=190 | y_test=[{np.min(y_hf[i2:]):.3g}, {np.max(y_hf[i2:]):.3g}] "
            f"| coarse_MAPE={coarse_mape:5.1f}% | max_cons={np.max(cons_errs):.2e} | {elapsed:5.2f}s"
        )

    npz_path = DATA_DIR / "nuclear_6disc_datasets.npz"
    np.savez_compressed(npz_path, **npz_payload)
    manifest["dataset_file"] = "data/nuclear_6disc_datasets.npz"
    manifest["dataset_sha256"] = _sha256_file(npz_path)
    manifest["dataset_bytes"] = int(npz_path.stat().st_size)
    manifest["total_hf_solves"] = int(N_TOTAL * len(DISCIPLINES))
    manifest["total_gen_seconds"] = float(time.perf_counter() - t_start)

    manifest_path = DATA_DIR / "manifest_nuclear_sha256.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Saved {npz_path.name} ({manifest['dataset_bytes']} bytes, sha256={manifest['dataset_sha256'][:16]}...) "
        f"in {manifest['total_gen_seconds']:.2f}s"
    )
    return manifest


if __name__ == "__main__":
    generate_all_datasets()
