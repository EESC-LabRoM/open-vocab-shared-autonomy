"""Verdict of calib_check.py.

Gates: arm_resid_mm <= max_resid_mm, arm_inlier >= min_inlier, |table_dz_mm| <= max_table_mm.
When the arm gates fail with fewer than min_close arm points, the capture does not constrain the fit: the verdict is
INCONCLUSIVE, not DRIFT. The table does not depend on the arm pose, so a failed table gate is always DRIFT.
"""


def judge(n_close, resid_mm, inlier, table_dz_mm,
          max_resid_mm=6.5, min_inlier=0.30, max_table_mm=8.0, min_close=10000):
    """Return (verdict, failed_gates). failed is [] unless verdict is DRIFT."""
    bad = []
    if not resid_mm <= max_resid_mm:  # nan-safe: nan resid counts as bad
        bad.append('arm_resid')
    if inlier < min_inlier:
        bad.append('arm_inlier')
    if table_dz_mm is not None and abs(table_dz_mm) > max_table_mm:
        bad.append('table')
    if not bad:
        return 'OK', []
    if 'table' in bad:
        return 'DRIFT', bad
    if n_close < min_close:
        return 'INCONCLUSIVE', []
    return 'DRIFT', bad
