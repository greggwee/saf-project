"""Denoised daily matrices from the return blocks (saf.denoise): BMN port, rcov parity, windows."""
import numpy as np
import pandas as pd

from saf.denoise import (DenoisedBlock, DenoisedSource, bai_ng_n_factors, bmn_covariance, denoise_block,
                         denoised_features, denoise_day, semicov_block)
from saf.realized import ANNUALIZATION, Window, daily_block
from tests.test_realized import synthetic_month


def _reference_bmn(r, k_max=10, floor=1e-12):
    """corrforecast bmn_factor, 15-min path (bai_ng_n_factors + bmn_covariance, pilot rcov, no
    pre-averaging), copied from branch feature/denoising-pit for parity."""
    T, p = r.shape
    km = int(min(k_max, p - 1, T - 1))
    eig = np.sort(np.linalg.eigvalsh(r.T @ r))[::-1]
    total = eig.sum()
    pen = (p + T) / (p * T) * np.log(p * T / (p + T))
    K = int(np.argmin([np.log(max((total - eig[:k].sum()) / (p * T), 1e-300)) + k * pen
                       for k in range(1, km + 1)]) + 1) if km >= 1 else 1
    K = max(1, min(K, k_max, T - 1, p - 1))
    pil = r.T @ r
    w, V = np.linalg.eigh(0.5 * (pil + pil.T))
    W = V[:, np.argsort(w)[::-1][:K]]
    f = r @ W / p
    pf, cross = np.sum(f ** 2, axis=0), r.T @ f
    scale = max(float(np.mean(np.sum(r ** 2, axis=0))), floor)
    pf = np.maximum(pf, floor * scale)
    b = cross / pf[None, :]
    e = r - f @ b.T
    pe = np.maximum(np.sum(e ** 2, axis=0), floor * scale)
    return (b * pf[None, :]) @ b.T + np.diag(pe), K


def _factor_returns(n=26, p=60, k=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, k)) @ rng.normal(size=(k, p)) * 2e-3 + rng.normal(size=(n, p)) * 1e-3


def test_bmn_matches_the_denoising_pipeline():
    for seed, p in ((0, 60), (1, 8), (2, 200)):
        r = _factor_returns(p=p, seed=seed)
        K = max(1, min(bai_ng_n_factors(r), 10, r.shape[0] - 1, p - 1))
        sig, K2 = bmn_covariance(r, K)
        ref, Kref = _reference_bmn(r)
        assert K2 == Kref
        np.testing.assert_allclose(sig, ref, rtol=1e-10, atol=1e-16)


def test_bmn_structure_psd_and_factor_count():
    r = _factor_returns(p=120, k=3, seed=4)
    assert bai_ng_n_factors(r) == 3                                   # planted factors recovered
    sig, K = bmn_covariance(r, 3)
    assert K == 3 and np.allclose(sig, sig.T) and np.linalg.eigvalsh(sig).min() > 0
    # 26 returns for 120 stocks: r'r has rank <= 26, BMN is full rank (factor part + diagonal)
    assert np.linalg.matrix_rank(r.T @ r) <= 26 and np.linalg.matrix_rank(sig) == 120


def test_rcov_reproduces_the_raw_window_exactly():
    """estimator='rcov' + the raw semicovariance give the same horizon measures as the raw blocks."""
    b = daily_block(synthetic_month("2024-07", seed=3), "2024-07")
    dn = denoise_block(b, "rcov")
    raw = Window.from_blocks([b], b.permnos)
    from saf.daily_store import MatrixWindow
    mw = MatrixWindow(b.permnos, dn.dates, dn.cov, semicov_block(b), dn.kept)
    wts = np.ones(len(raw.dates))
    for neg in (False, True):
        np.testing.assert_allclose(mw.correlation(wts, negative=neg), raw.correlation(wts, negative=neg),
                                   rtol=1e-5, atol=1e-6)


def test_denoise_day_overnight_and_kept_stocks():
    rng = np.random.default_rng(0)
    R = np.vstack([rng.normal(size=(1, 5)) * 0.01, _factor_returns(p=5, k=1, seed=1)])
    kept = np.array([True, True, False, True, True])
    cov, semi, K = denoise_day(R, kept, "bmn")
    assert K >= 1 and (cov[2] == 0).all() and (cov[:, 2] == 0).all() and (semi[2] == 0).all()
    idx = np.flatnonzero(kept)
    sig, _ = bmn_covariance(R[1:, idx], K)
    on = R[0, idx]
    np.testing.assert_allclose(cov[np.ix_(idx, idx)], ANNUALIZATION * (sig + np.outer(on, on)))
    Rn = np.minimum(R[:, idx], 0)
    np.testing.assert_allclose(semi[np.ix_(idx, idx)], ANNUALIZATION * Rn.T @ Rn)


def test_block_roundtrip_and_source_windows(tmp_path):
    blocks = [daily_block(synthetic_month(m, seed=s), m) for s, m in enumerate(("2024-06", "2024-07"))]
    daily, dn_dir = tmp_path / "daily", tmp_path / "bmn"
    daily.mkdir(); dn_dir.mkdir()
    for b, m in zip(blocks, ("2024-06", "2024-07")):
        b.save(daily / f"{m}.npz")
        denoise_block(b, "bmn").save(dn_dir / f"{m}.npz")
    back = DenoisedBlock.load(dn_dir / "2024-07.npz")
    np.testing.assert_array_equal(back.cov, denoise_block(blocks[1], "bmn").cov)
    src = DenoisedSource(dn_dir, daily)
    perm = np.r_[blocks[0].permnos[::-1], 999]                         # any order, one unknown stock
    w = src.window(perm, ["2024-06", "2024-07"], end=pd.Timestamp("2024-07-15"), n_days=10)
    assert len(w.dates) == 10 and w.dates[-1] <= np.datetime64("2024-07-15")
    assert not w.kept[:, -1].any() and (w.cov[:, -1] == 0).all()
    j = np.searchsorted(back.permnos, perm[0])
    d = np.flatnonzero(back.dates == w.dates[-1])[0]
    assert np.isclose(w.cov[-1, 0, 0], back.cov[d, j, j])
    assert src.window(perm, ["2023-01"]).dates.size == 0


def _chars(permnos, seed=0):
    from saf.characteristics import RANKED
    rng = np.random.default_rng(seed)
    c = pd.DataFrame({"permno": permnos, "sector": np.array([10, 10, 20, 20, 30])[:len(permnos)],
                      "beta": rng.normal(1, 0.3, len(permnos))})
    for k in RANKED:
        c[k] = rng.normal(size=len(permnos))
    return c


def test_rcov_features_equal_the_raw_build(tmp_path):
    """estimator='rcov': every one of the 25 features equals the raw (return-based) build."""
    from saf.characteristics import loadings
    from saf.pairs import EXP, FEATURES, frc_features, realized_features, sector_features
    months = ("2024-05", "2024-06", "2024-07")
    blocks = [daily_block(synthetic_month(m, seed=s), m) for s, m in enumerate(months)]
    daily, dn_dir = tmp_path / "daily", tmp_path / "rcov"
    daily.mkdir(); dn_dir.mkdir()
    for b, m in zip(blocks, months):
        b.save(daily / f"{m}.npz")
        denoise_block(b, "rcov").save(dn_dir / f"{m}.npz")
    perm = blocks[-1].permnos
    chars = _chars(perm)
    iu = np.triu_indices(len(perm), 1)
    pairs = pd.DataFrame({"month": pd.Timestamp("2024-07-01"), "permno_i": perm[iu[0]], "permno_j": perm[iu[1]]})
    got = denoised_features(DenoisedSource(dn_dir, daily), "2024-07", chars, pairs)
    win = Window.from_blocks(blocks, perm)
    feats, covs, kept, _ = realized_features(win, pd.Timestamp("2024-07-01"))
    c = chars.set_index("permno")
    feats.update(frc_features(covs, kept, loadings(c).to_numpy())[0])
    feats.update(sector_features({k: feats[k] for k in EXP}, c["sector"].to_numpy()))
    for name in FEATURES:
        np.testing.assert_allclose(got[name].to_numpy(), feats[name][iu].astype(np.float32), rtol=2e-4,
                                   atol=2e-5, err_msg=name)
    # BMN changes the covariance-based features but not the downside (semicov) ones
    bmn_dir = tmp_path / "bmn"
    bmn_dir.mkdir()
    for b, m in zip(blocks, months):
        denoise_block(b, "bmn").save(bmn_dir / f"{m}.npz")
    bmn = denoised_features(DenoisedSource(bmn_dir, daily), "2024-07", chars, pairs)
    np.testing.assert_allclose(bmn["RCneg_m"], got["RCneg_m"], rtol=1e-5, atol=1e-6)
    assert not np.allclose(bmn["RC_m"], got["RC_m"])
