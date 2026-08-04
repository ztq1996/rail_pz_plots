"""Build aligned DP2 v3p1 test-set photo-z point-estimate tables (4-band & 6-band).

Adapted from ``convert_qp_to_pz_cat.py``.  For each band we read the six RAIL
qp ensembles (bpz, dnf, fzboost, gpz, knn, tpz), align them to the test set, and
write one parquet holding the true redshift + photometry + all point estimates.

Alignment: the qp rows are row-ordered to the test file, and every ensemble's
``ancil`` carries the true ``redshift`` that was passed through the estimate
stage.  We assert ``ancil['redshift'] == test['redshift']`` per algorithm and
fail loudly on any mismatch, so a misaligned file can never be written.

z_best is not stored in the ancil, so it is computed from the PDFs with the
production estimator ``pz_fast.compute_zbest`` (identical to RAIL's best-point
estimate to ~1e-15).

Run in the ``rail_env`` env::

    python build_dp2_test_pz_cat.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import qp
import tables_io

# production_lsdb/scripts holds the zbest estimator used for the tract tables.
SCRIPTS_DIR = "/sdf/data/rubin/user/ztq1996/photoz/dp2/production_lsdb/scripts"
sys.path.insert(0, SCRIPTS_DIR)
from pz_fast import compute_zbest  # noqa: E402

# 6 production algorithms (no cmnn; lephare excluded per request).
METHOD_LIST = ["bpz", "dnf", "fzboost", "gpz", "knn", "tpz"]

TEST_FILE = "/sdf/data/rubin/shared/pz/data/test/test_som_mc_matched_v3p1.hdf5"
QP_ROOT = "/home/z/ztq1996/pz/projects/dp2_v3p1/data"
QP_DIRS = {"4band": "gold_dp2_4band", "6band": "gold_dp2_6band"}

# Columns copied straight from the test file (true z, ids, coords, photometry).
BANDS = ["u", "g", "r", "i", "z", "y"]
BASE_COLS = ["objectId", "redshift", "z_flag", "coord_ra", "coord_dec"]
MAG_COLS = [f"{b}_gaap1p0Mag" for b in BANDS]

OUT_DIR = "./data"
MODE_GRID = np.linspace(0, 3, 301)


def build_band(band: str, qp_dir: str, test: dict) -> pd.DataFrame:
    redshift = np.asarray(test["redshift"], dtype=float)
    n_obj = len(redshift)

    df = pd.DataFrame({c: np.asarray(test[c]) for c in BASE_COLS if c in test})
    for c in MAG_COLS:
        if c in test:
            df[c] = np.asarray(test[c], dtype=float)

    for method in METHOD_LIST:
        filename = os.path.join(QP_ROOT, qp_dir, f"output_estimate_{method}.hdf5")
        print(f"[{band}] reading {method}: {filename}")
        ens = qp.read(filename)

        if ens.npdf != n_obj:
            raise ValueError(
                f"[{band}] {method}: npdf={ens.npdf} != test rows {n_obj}"
            )
        # Hard alignment guard: the ancil's true z must match the test file's,
        # row for row, or the ordering assumption is wrong.
        anc = ens.ancil
        if anc is None or "redshift" not in anc:
            raise ValueError(f"[{band}] {method}: ancil has no 'redshift' to verify alignment")
        anc_z = np.asarray(anc["redshift"]).ravel()
        if not np.allclose(anc_z, redshift, rtol=0, atol=1e-6, equal_nan=True):
            raise ValueError(f"[{band}] {method}: ancil redshift != test redshift (misaligned)")
        print(f"[{band}] {method}: alignment OK ({n_obj} objects)")

        def _try(col, fn):
            try:
                df[f"{method}_{col}"] = fn()
            except Exception as exc:  # noqa: BLE001 - record which stat failed, keep going
                print(f"[{band}] {method}: {col} failed: {exc}")

        _try("z_mean", lambda: ens.mean().ravel())
        _try("z_median", lambda: ens.median().ravel())
        # z_mode is already in the ancil; fall back to a grid search if absent.
        if anc is not None and "zmode" in anc:
            df[f"{method}_z_mode"] = np.asarray(anc["zmode"]).ravel()
        else:
            _try("z_mode", lambda: ens.mode(grid=MODE_GRID).ravel())
        _try("z_best", lambda: compute_zbest(ens))
        _try("z_err68_low", lambda: ens.ppf(0.16).ravel())
        _try("z_err68_high", lambda: ens.ppf(0.84).ravel())
        _try("z_err95_low", lambda: ens.ppf(0.025).ravel())
        _try("z_err95_high", lambda: ens.ppf(0.975).ravel())

    return df


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"reading test set: {TEST_FILE}")
    test = tables_io.read(TEST_FILE)

    for band, qp_dir in QP_DIRS.items():
        df = build_band(band, qp_dir, test)
        out = os.path.join(OUT_DIR, f"dp2_test_pz_cat_{band}.parquet")
        df.to_parquet(out)
        print(f"[{band}] wrote {out}: {len(df)} rows x {len(df.columns)} cols")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
