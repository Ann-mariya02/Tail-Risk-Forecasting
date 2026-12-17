"""
Regime-Informed Tail-Risk Forecasting for a 60:40 Stock–Bond Portfolio
======================================================================
One-day-ahead Value-at-Risk (VaR) and Expected Shortfall (ES) at 95% and 99%.

Research question:
Does incorporating statistically identified latent market regimes (Gaussian HMM)
improve the accuracy of VaR and ES forecasts for a daily-rebalanced 60:40 SPY/IEF
portfolio, compared with conventional covariance forecasters and simple baselines?
"""

import hashlib
import importlib.util
import logging
import os
import subprocess
import sys
import time
import warnings

for pkg in ["hmmlearn", "arch", "statsmodels", "tabulate", "scikit-learn"]:
    mod = "sklearn" if pkg == "scikit-learn" else pkg
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from hmmlearn.base import ConvergenceMonitor
from hmmlearn.hmm import GaussianHMM
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import xlogy
from scipy.stats import chi2, norm
from sklearn.covariance import LedoitWolf
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")
logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
os.makedirs("outputs", exist_ok=True)
os.makedirs("figures", exist_ok=True)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CFG = dict(
    DATA_FILE="spy_ief_returns.csv",
    W=np.array([0.60, 0.40]),  # SPY, IEF
    N_WARMUP=1250,
    N_VALID=1250,
    ALPHAS=(0.95, 0.99),
    ROLL=[60, 90, 120, 252],
    EWMA=[0.90, 0.94, 0.96, 0.98],
    LW=[60, 90, 120, 252],
    DCC=[(0.01, 0.97), (0.02, 0.95), (0.02, 0.97), (0.03, 0.95)],
    DCC_MIN_WINDOW=500,
    REFIT=21,
    HS=[250, 500],
    HMM_WINDOW=1250,
    HMM_REFIT=21,
    HMM_MAXITER=1000,
    HMM_TOL=1e-4,
    HMM_MIN_OCC=0.02,
    HMM_MIN_PERSIST=0.60,
    HMM_MIN_VOLRATIO=1.5,
)
W = CFG["W"]
ALPHAS = CFG["ALPHAS"]

INIT_CUTS = {
    2: [(0.75,), (0.85,), (0.92,)],
    3: [(0.50, 0.85), (0.40, 0.80), (0.60, 0.92)],
}
HMM_CANDS = {
    "hmm_k2_zero": (2, True),
    "hmm_k2_free": (2, False),
    "hmm_k3_zero": (3, True),
}
GARCH_LOG = []


# ---------------------------------------------------------------------------
# 1. Data Loading & Descriptive Statistics
# ---------------------------------------------------------------------------
def locate_data(path):
    if os.path.exists(path):
        return path
    raise FileNotFoundError(
        f"{path} not found. Place it in the working directory before running this script."
    )


def lb_p(x, lags=10):
    return float(acorr_ljungbox(x, lags=[lags], return_df=True)["lb_pvalue"].iloc[0])


# ---------------------------------------------------------------------------
# 2. Covariance Forecasters & Simple Baselines
# ---------------------------------------------------------------------------
def rolling_covariance(data, window):
    out = pd.DataFrame(index=data.index, columns=["var_SPY", "var_IEF", "cov"], dtype=float)
    out["var_SPY"] = data["SPY_ret"].rolling(window).var().shift(1)
    out["var_IEF"] = data["IEF_ret"].rolling(window).var().shift(1)
    out["cov"] = data["SPY_ret"].rolling(window).cov(data["IEF_ret"]).shift(1)
    return out


def ewma_covariance(data, lam, seed_window=60):
    v = data.to_numpy(float)
    n = len(v)
    res = np.full((n, 3), np.nan)
    c = (v[:seed_window].T @ v[:seed_window]) / seed_window
    for t in range(seed_window, n):
        res[t] = [c[0, 0], c[1, 1], c[0, 1]]
        x = v[t].reshape(2, 1)
        c = lam * c + (1 - lam) * (x @ x.T)
    return pd.DataFrame(res, index=data.index, columns=["var_SPY", "var_IEF", "cov"])


def ledoit_wolf_covariance(data, window):
    v = data.to_numpy(float)
    n = len(v)
    res = np.full((n, 3), np.nan)
    for t in range(window, n):
        cm = LedoitWolf().fit(v[t - window : t]).covariance_
        res[t] = [cm[0, 0], cm[1, 1], cm[0, 1]]
    return pd.DataFrame(res, index=data.index, columns=["var_SPY", "var_IEF", "cov"])


def dcc_garch_covariance(data, a, b, min_window=500, refit_freq=21):
    """Walk-forward univariate zero-mean GARCH(1,1) + DCC(a,b) correlation recursion."""
    spy = data["SPY_ret"].to_numpy() * 100
    ief = data["IEF_ret"].to_numpy() * 100
    n = len(data)
    vs, vi, cv, cr = (np.full(n, np.nan) for _ in range(4))
    ps = pi_ = v_s = v_i = e_s = e_i = Qbar = Q = z = None

    for t in range(min_window, n):
        if t == min_window or (t - min_window) % refit_freq == 0:
            tr_s, tr_i = spy[t - min_window : t], ief[t - min_window : t]
            rs = arch_model(tr_s, mean="Zero", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
            ri = arch_model(tr_i, mean="Zero", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
            ok = (rs.convergence_flag == 0) and (ri.convergence_flag == 0)
            GARCH_LOG.append({"date": data.index[t], "a": a, "b": b, "garch_converged": ok})
            if ok or ps is None:
                ps, pi_ = rs.params, ri.params
                v_s = float(np.asarray(rs.conditional_volatility)[-1] ** 2)
                v_i = float(np.asarray(ri.conditional_volatility)[-1] ** 2)
                e_s, e_i = float(tr_s[-1]), float(tr_i[-1])
                sr = np.column_stack(
                    [np.asarray(rs.std_resid, float), np.asarray(ri.std_resid, float)]
                )
                sr = sr[np.isfinite(sr).all(axis=1)]
                Qbar = np.cov(sr, rowvar=False, ddof=1)
                Q = Qbar.copy()
                for j in range(len(sr) - 1):
                    zj = sr[j].reshape(2, 1)
                    Q = (1 - a - b) * Qbar + a * (zj @ zj.T) + b * Q
                z = sr[-1].reshape(2, 1)

        h_s = ps["omega"] + ps["alpha[1]"] * e_s**2 + ps["beta[1]"] * v_s
        h_i = pi_["omega"] + pi_["alpha[1]"] * e_i**2 + pi_["beta[1]"] * v_i
        Qt = (1 - a - b) * Qbar + a * (z @ z.T) + b * Q
        d = np.sqrt(np.diag(Qt))
        rho = float(np.clip((Qt / np.outer(d, d))[0, 1], -1, 1))
        vs[t], vi[t] = h_s / 1e4, h_i / 1e4
        cv[t] = rho * np.sqrt(h_s) * np.sqrt(h_i) / 1e4
        cr[t] = rho
        v_s, v_i = h_s, h_i
        e_s, e_i = spy[t], ief[t]
        z = np.array([[spy[t] / np.sqrt(h_s)], [ief[t] / np.sqrt(h_i)]])
        Q = Qt

    return pd.DataFrame({"var_SPY": vs, "var_IEF": vi, "cov": cv, "corr": cr}, index=data.index)


def portfolio_sigma(cov_df):
    var = (
        W[0] ** 2 * cov_df["var_SPY"]
        + W[1] ** 2 * cov_df["var_IEF"]
        + 2 * W[0] * W[1] * cov_df["cov"]
    )
    return np.sqrt(var)


def historical_simulation(loss_s, window):
    L = loss_s.to_numpy(float)
    n = len(L)
    out = {f"VaR_{int(a * 100)}": np.full(n, np.nan) for a in ALPHAS}
    out.update({f"ES_{int(a * 100)}": np.full(n, np.nan) for a in ALPHAS})
    win = sliding_window_view(L, window)[:-1]
    srt = np.sort(win, axis=1)
    for a in ALPHAS:
        k = int(a * 100)
        q = np.quantile(srt, a, axis=1)
        es = np.array([row[row >= v].mean() for row, v in zip(srt, q)])
        out[f"VaR_{k}"][window:] = q
        out[f"ES_{k}"][window:] = es
    return pd.DataFrame(out, index=loss_s.index)


def static_normal_sigma(port_s, min_obs=250):
    return port_s.expanding(min_periods=min_obs).std().shift(1)


# ---------------------------------------------------------------------------
# 3. VaR and ES Mapping Functions
# ---------------------------------------------------------------------------
def normal_var_es(sigma, alphas=ALPHAS):
    out = {}
    for a in alphas:
        z = norm.ppf(a)
        k = int(a * 100)
        out[f"VaR_{k}"] = sigma * z
        out[f"ES_{k}"] = sigma * norm.pdf(z) / (1 - a)
    return pd.DataFrame(out)


def t_var_es(sigma, nu, alphas=ALPHAS):
    c = np.sqrt((nu - 2) / nu)
    out = {}
    for a in alphas:
        q = stats.t.ppf(a, nu)
        k = int(a * 100)
        out[f"VaR_{k}"] = sigma * c * q
        out[f"ES_{k}"] = sigma * c * stats.t.pdf(q, nu) / (1 - a) * (nu + q**2) / (nu - 1)
    return pd.DataFrame(out)


def fit_nu(z):
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]

    def nll(nu):
        c = np.sqrt((nu - 2) / nu)
        return -(stats.t.logpdf(z / c, nu) - np.log(c)).sum()

    return float(minimize_scalar(nll, bounds=(2.1, 60), method="bounded").x)


def mixture_var_es(P, mu_L, s, alphas=ALPHAS):
    """Exact quantile and ES of a K-component Normal mixture."""
    out = {}
    for a in alphas:
        k = int(a * 100)
        lo = (mu_L - 8 * s).min(axis=1)
        hi = (mu_L + 8 * s).max(axis=1)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            cdf = (P * norm.cdf((mid[:, None] - mu_L) / s)).sum(axis=1)
            lo = np.where(cdf < a, mid, lo)
            hi = np.where(cdf < a, hi, mid)
        v = 0.5 * (lo + hi)
        d = (v[:, None] - mu_L) / s
        tail = (P * (mu_L * (1 - norm.cdf(d)) + s * norm.pdf(d))).sum(axis=1)
        out[f"VaR_{k}"] = v
        out[f"ES_{k}"] = tail / (1 - a)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# 4. Evaluation Measures
# ---------------------------------------------------------------------------
def bern_ll(x, nx, p):
    return xlogy(x, p) + xlogy(nx, 1 - p)


def kupiec(b, a):
    n, x = len(b), int(b.sum())
    p0 = 1 - a
    lr = max(0.0, 2 * (bern_ll(x, n - x, x / n) - bern_ll(x, n - x, p0)))
    return lr, chi2.sf(lr, 1)


def christoffersen_ind(b):
    p, c = b[:-1], b[1:]
    n00 = int(((p == 0) & (c == 0)).sum())
    n01 = int(((p == 0) & (c == 1)).sum())
    n10 = int(((p == 1) & (c == 0)).sum())
    n11 = int(((p == 1) & (c == 1)).sum())
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    p01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    p11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    ll1 = bern_ll(n01, n00, p01) + bern_ll(n11, n10, p11)
    ll0 = bern_ll(n01 + n11, n00 + n10, pi)
    lr = max(0.0, 2 * (ll1 - ll0))
    return lr, chi2.sf(lr, 1)


def pinball(L, V, a):
    d = L - V
    return np.where(d >= 0, a * d, (a - 1) * d)


def fz0(L, V, E, a):
    return V / E - 1 + np.log(E) + np.maximum(L - V, 0) / ((1 - a) * E)


def es_exceedance_test(L, V, E, min_n=5):
    ex = L > V
    if ex.sum() < min_n:
        return np.nan, np.nan
    r = (L[ex] - E[ex]) / E[ex]
    t = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
    return float(r.mean()), float(1 - stats.t.cdf(t, len(r) - 1))


def evaluate(fc, loss, idx, label):
    L = loss.loc[idx].to_numpy(float)
    rows, scores = [], {}
    for a in ALPHAS:
        k = int(a * 100)
        V = fc.loc[idx, f"VaR_{k}"].to_numpy(float)
        E = fc.loc[idx, f"ES_{k}"].to_numpy(float)
        assert np.isfinite(V).all() and np.isfinite(E).all() and (V > 0).all() and (E > V).all(), (
            f"{label}: invalid VaR/ES"
        )
        b = (L > V).astype(int)
        lr_uc, p_uc = kupiec(b, a)
        lr_i, p_i = christoffersen_ind(b)
        p_cc = chi2.sf(lr_uc + lr_i, 2)
        es_gap, p_es = es_exceedance_test(L, V, E)
        ql, fz = pinball(L, V, a), fz0(L, V, E, a)
        scores[k] = pd.DataFrame({"QL": ql, "FZ0": fz}, index=idx)
        rows.append(
            dict(
                model=label,
                level=k,
                n=len(L),
                breaches=int(b.sum()),
                expected=1 - a,
                rate=b.mean(),
                Kupiec_p=p_uc,
                IND_p=p_i,
                CC_p=p_cc,
                QL=ql.mean(),
                FZ0=fz.mean(),
                mean_VaR=V.mean(),
                mean_ES=E.mean(),
                ES_excess_mean=es_gap,
                ES_test_p=p_es,
            )
        )
    return pd.DataFrame(rows), scores


def dm_test(d):
    d = np.asarray(d, float)
    n = len(d)
    dbar = d.mean()
    h = int(np.floor(n ** (1 / 3)))
    u = d - dbar
    var = (u @ u) / n
    for lag in range(1, h + 1):
        w = 1 - lag / (h + 1)
        var += 2 * w * (u[lag:] @ u[:-lag]) / n
    stat = dbar / np.sqrt(var / n)
    return float(stat), float(2 * (1 - norm.cdf(abs(stat))))


# ---------------------------------------------------------------------------
# 5. Gaussian HMM — Fitting, Convergence Diagnostics & Walk-Forward Forecast
# ---------------------------------------------------------------------------
class StrictMonitor(ConvergenceMonitor):
    """Stores the full log-likelihood path; converged only on non-negative improvement < tol."""

    def __init__(self, tol, n_iter, verbose=False):
        super().__init__(tol, n_iter, verbose)
        self.path = []

    def _reset(self):
        super()._reset()
        self.path = []

    def report(self, log_prob):
        self.path.append(float(log_prob))
        super().report(log_prob)

    @property
    def converged(self):
        h = self.history
        return self.iter >= self.n_iter or (len(h) >= 2 and 0.0 <= h[-1] - h[-2] < self.tol)


def _vol_proxy(Xs):
    v = (np.abs(Xs) / Xs.std(axis=0)).sum(axis=1)
    return pd.Series(v).rolling(10, min_periods=1).mean().to_numpy()


def _init_from_cuts(Xs, K, cuts, zero_mean):
    lab = np.digitize(_vol_proxy(Xs), np.quantile(_vol_proxy(Xs), cuts))
    mu = np.zeros((K, 2))
    cv = np.zeros((K, 2, 2))
    for k in range(K):
        sub = Xs[lab == k]
        if len(sub) < 10:
            sub = Xs
        cv[k] = np.cov(sub, rowvar=False) + 1e-6 * np.eye(2)
        if not zero_mean:
            mu[k] = sub.mean(axis=0)
    A = np.full((K, K), 0.05 / (K - 1))
    np.fill_diagonal(A, 0.95)
    return np.full(K, 1.0 / K), A, mu, cv


def _fit_one(Xs, K, zero_mean, cuts):
    pi, A, mu, cv = _init_from_cuts(Xs, K, cuts, zero_mean)
    m = GaussianHMM(
        n_components=K,
        covariance_type="full",
        n_iter=CFG["HMM_MAXITER"],
        tol=CFG["HMM_TOL"],
        min_covar=1e-6,
        covars_prior=1e-4,
        covars_weight=1,
        means_prior=0.0,
        means_weight=1e10 if zero_mean else 0.0,
        init_params="",
        params="stmc",
        random_state=RANDOM_STATE,
        implementation="log",
    )
    m.monitor_ = StrictMonitor(CFG["HMM_TOL"], CFG["HMM_MAXITER"], False)
    m.startprob_, m.transmat_, m.means_, m.covars_ = pi, A, mu, cv
    m.fit(Xs)
    return m


def _assess(m, Xs, K):
    path = np.array(m.monitor_.path)
    d = np.diff(path)
    monotone = bool(d.min() >= -1e-3) if len(d) else True
    hit_max = m.monitor_.iter >= CFG["HMM_MAXITER"]
    covs = np.asarray(m.covars_)
    finite = all(np.isfinite(x).all() for x in (m.startprob_, m.transmat_, m.means_, covs))
    pd_ok = finite and all(np.linalg.eigvalsh((c + c.T) / 2).min() > 0 for c in covs)
    sv = np.array([W @ c @ W for c in covs])
    srt = np.sort(sv)
    ratio = float((srt[1:] / srt[:-1]).min()) if finite else np.nan
    occ = np.bincount(m.predict(Xs), minlength=K) / len(Xs)
    persist = float(np.diag(m.transmat_).min())
    conv = monotone and not hit_max
    ok = bool(
        conv
        and pd_ok
        and occ.min() >= CFG["HMM_MIN_OCC"]
        and persist >= CFG["HMM_MIN_PERSIST"]
        and ratio >= CFG["HMM_MIN_VOLRATIO"]
    )
    return dict(
        ll=float(m.score(Xs)),
        n_iter=int(m.monitor_.iter),
        min_delta=float(d.min()) if len(d) else 0.0,
        monotone=monotone,
        hit_max_iter=hit_max,
        converged=conv,
        pd_ok=pd_ok,
        min_occ=float(occ.min()),
        min_persist=persist,
        vol_ratio=ratio,
        accepted=ok,
    )


def _order_states(m):
    sv = np.array([W @ c @ W for c in m.covars_])
    o = np.argsort(sv)
    m.startprob_ = m.startprob_[o]
    m.transmat_ = m.transmat_[np.ix_(o, o)]
    m.means_ = m.means_[o]
    m.covars_ = np.asarray(m.covars_)[o]
    return m


def fit_hmm_robust(Xs, K, zero_mean, fallback=None):
    """Fit HMM on percentage returns with deterministic volatility-split initialisations."""
    cands = []
    for cuts in INIT_CUTS[K]:
        try:
            m = _fit_one(Xs, K, zero_mean, cuts)
            a = _assess(m, Xs, K)
            a["cuts"] = str(cuts)
        except Exception as e:
            m, a = None, dict(
                ll=-np.inf, accepted=False, converged=False, error=str(e), cuts=str(cuts)
            )
        cands.append((m, a))

    good = [(m, a) for m, a in cands if a.get("accepted")]
    if good:
        m, a = max(good, key=lambda x: x[1]["ll"])
        status = "accepted"
    elif fallback is not None:
        m, a = fallback[0], dict(fallback[1])
        status = "carried_forward"
    else:
        valid = [(m, a) for m, a in cands if m is not None]
        m, a = max(valid, key=lambda x: x[1]["ll"])
        status = "forced"

    info = dict(
        status=status,
        n_accepted=len(good),
        n_candidates=len(cands),
        cand_converged=[bool(a_.get("converged")) for _, a_ in cands],
        cand_min_delta=[a_.get("min_delta", np.nan) for _, a_ in cands],
        **{
            k: a.get(k)
            for k in [
                "ll",
                "n_iter",
                "min_delta",
                "converged",
                "min_persist",
                "vol_ratio",
                "min_occ",
                "cuts",
            ]
        },
    )
    if status != "carried_forward":
        m = _order_states(m)
    return m, info


def _log_emission(x, m):
    return np.column_stack(
        [
            stats.multivariate_normal.logpdf(x, mean=m.means_[k], cov=m.covars_[k])
            for k in range(m.n_components)
        ]
    )


def _filter_window(Xs, m):
    logB = _log_emission(Xs, m)
    A = m.transmat_
    a = m.startprob_ * np.exp(logB[0] - logB[0].max())
    a /= a.sum()
    for t in range(1, len(Xs)):
        a = (a @ A) * np.exp(logB[t] - logB[t].max())
        a /= a.sum()
    return a


def walk_forward_hmm(X, dates, start, end, K, zero_mean, window=None, refit=None):
    """Causal walk-forward one-step-ahead HMM forecasting for positions [start, end)."""
    window = window or CFG["HMM_WINDOW"]
    refit = refit or CFG["HMM_REFIT"]
    n_out = end - start
    P = np.zeros((n_out, K))
    MU = np.zeros((n_out, K, 2))
    CV = np.zeros((n_out, K, 2, 2))
    logs = []
    model = alpha = last_good = None

    for j in range(n_out):
        t = start + j
        assert t - window >= 0
        if j % refit == 0:
            Xw = X[t - window : t] * 100.0
            model, info = fit_hmm_robust(Xw, K, zero_mean, fallback=last_good)
            if info["status"] == "accepted":
                last_good = (
                    model,
                    {
                        k_: info[k_]
                        for k_ in [
                            "ll",
                            "n_iter",
                            "min_delta",
                            "converged",
                            "min_persist",
                            "vol_ratio",
                            "min_occ",
                            "cuts",
                        ]
                    },
                )
            alpha = _filter_window(Xw, model)
            info.update(
                refit_date=dates[t],
                window_start=dates[t - window],
                window_end=dates[t - 1],
                position=t,
            )
            logs.append(info)

        pred = alpha @ model.transmat_
        P[j] = pred
        MU[j] = model.means_ / 100.0
        CV[j] = np.asarray(model.covars_) / 1e4
        lb = _log_emission((X[t] * 100.0).reshape(1, -1), model)[0]
        alpha = pred * np.exp(lb - lb.max())
        alpha /= alpha.sum()

    return dict(P=P, MU=MU, CV=CV, index=dates[start:end]), pd.DataFrame(logs)


def hmm_sigma(res):
    P, MU, CV = res["P"], res["MU"], res["CV"]
    mbar = (P[:, :, None] * MU).sum(1)
    dev = MU - mbar[:, None, :]
    S = (P[:, :, None, None] * (CV + dev[:, :, :, None] * dev[:, :, None, :])).sum(1)
    return pd.Series(np.sqrt(np.einsum("i,nij,j->n", W, S, W)), index=res["index"])


def hmm_mixture_inputs(res):
    s = np.sqrt(np.einsum("i,nkij,j->nk", W, res["CV"], W))
    mu_L = -np.einsum("i,nki->nk", W, res["MU"])
    return res["P"], mu_L, s


def family(name):
    for pre, fam in [
        ("rolling_", "Rolling"),
        ("ewma_", "EWMA"),
        ("ledoit_wolf_", "Ledoit-Wolf"),
        ("dcc_", "DCC-GARCH"),
        ("hs_", "Historical simulation"),
        ("static_normal", "Static Normal"),
        ("hmm_", "HMM"),
    ]:
        if name.startswith(pre):
            return fam
    return "Other"


def conv_summary(lg, label):
    return dict(
        set=label,
        refits=len(lg),
        accepted=int((lg.status == "accepted").sum()),
        carried_forward=int((lg.status == "carried_forward").sum()),
        forced=int((lg.status == "forced").sum()),
        chosen_fit_converged=int(lg.converged.sum()),
        candidate_fits_converged_share=float(np.mean(np.concatenate(lg.cand_converged.to_numpy()))),
        worst_loglik_drop=float(
            np.nanmin(np.concatenate([np.array(x, float) for x in lg.cand_min_delta]))
        ),
        median_iterations=float(lg.n_iter.median()),
        median_persistence=float(lg.min_persist.median()),
        median_variance_ratio=float(lg.vol_ratio.median()),
    )


def perturb_test(R, loss, dates, position):
    """Look-ahead (leakage) unit test: verify forecasts at <= t are unaffected by shocks at t."""
    Rp = R.copy()
    Rp.iloc[position, 0] += 0.08
    Rp.iloc[position, 1] -= 0.03
    cut = position + 3
    checks = {}
    for nm, f in [
        ("rolling_60", lambda d: rolling_covariance(d, 60)),
        ("ewma_0.90", lambda d: ewma_covariance(d, 0.90)),
        ("ledoit_wolf_60", lambda d: ledoit_wolf_covariance(d, 60)),
    ]:
        a = f(R.iloc[:cut])
        b = f(Rp.iloc[:cut])
        same_up_to_t = np.allclose(
            a.iloc[: position + 1].to_numpy(), b.iloc[: position + 1].to_numpy(), equal_nan=True
        )
        changed_after = not np.allclose(
            a.iloc[position + 1 :].to_numpy(), b.iloc[position + 1 :].to_numpy()
        )
        checks[nm] = (same_up_to_t, changed_after)

    hs_a = historical_simulation(loss.iloc[:cut], 250)
    lp = loss.copy()
    lp.iloc[position] -= 0.08
    hs_b = historical_simulation(lp.iloc[:cut], 250)
    checks["hs_250"] = (
        np.allclose(
            hs_a.iloc[: position + 1].to_numpy(),
            hs_b.iloc[: position + 1].to_numpy(),
            equal_nan=True,
        ),
        not np.allclose(
            hs_a.iloc[position + 1 :].to_numpy(), hs_b.iloc[position + 1 :].to_numpy()
        ),
    )

    s, e = position - 10, position + 3
    ra, _ = walk_forward_hmm(R.to_numpy(float), dates, s, e, 2, True)
    rb, _ = walk_forward_hmm(Rp.to_numpy(float), dates, s, e, 2, True)
    k = position - s
    checks["hmm_k2_zero"] = (
        np.allclose(ra["P"][: k + 1], rb["P"][: k + 1])
        and np.allclose(ra["CV"][: k + 1], rb["CV"][: k + 1]),
        not np.allclose(ra["P"][k + 1 :], rb["P"][k + 1 :]),
    )
    return checks


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    print("Setup complete.")

    # Verify mixture VaR/ES routine against closed-form Normal case
    _s = np.array([[0.01, 0.01]])
    _P = np.array([[0.3, 0.7]])
    _m = np.zeros((1, 2))
    _chk = mixture_var_es(_P, _m, _s)
    assert abs(_chk["VaR_99"].iloc[0] - 0.01 * norm.ppf(0.99)) < 1e-9
    assert abs(_chk["ES_99"].iloc[0] - 0.01 * norm.pdf(norm.ppf(0.99)) / 0.01) < 1e-9

    # 1. Load data
    data_path = locate_data(CFG["DATA_FILE"])
    with open(data_path, "rb") as f:
        md5_hash = hashlib.md5(f.read()).hexdigest()
    print(f"Data file: {data_path} | md5: {md5_hash}")

    raw = pd.read_csv(data_path, parse_dates=["Date"]).set_index("Date").sort_index()
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    assert raw[["SPY_ret", "IEF_ret"]].notna().all().all()
    assert (raw[["SPY_ret", "IEF_ret"]].abs() < 0.5).all().all(), "Implausible daily log return"
    gaps = raw.index.to_series().diff().dt.days.dropna()
    print(
        f"Observations: {len(raw)} | {raw.index.min().date()} to {raw.index.max().date()} "
        f"| max calendar gap: {int(gaps.max())} days"
    )
    print(raw["period"].value_counts().to_string())

    # Daily-rebalanced 60:40 portfolio
    spy_s, ief_s = np.expm1(raw["SPY_ret"]), np.expm1(raw["IEF_ret"])
    port = np.log1p(W[0] * spy_s + W[1] * ief_s).rename("port_ret")
    loss = (-port).rename("loss")
    N = len(raw)
    I_VAL0 = CFG["N_WARMUP"]
    I_TEST0 = CFG["N_WARMUP"] + CFG["N_VALID"]
    dates = raw.index
    val_dates, test_dates = dates[I_VAL0:I_TEST0], dates[I_TEST0:]

    split = pd.DataFrame(
        {
            "Segment": ["Warm-up", "Validation", "Test"],
            "Start": [dates[0].date(), val_dates[0].date(), test_dates[0].date()],
            "End": [dates[I_VAL0 - 1].date(), val_dates[-1].date(), test_dates[-1].date()],
            "Observations": [I_VAL0, len(val_dates), len(test_dates)],
        }
    )
    print("
Data split:
", split.to_string(index=False))
    split.to_csv("outputs/data_split.csv", index=False)

    desc = pd.DataFrame(
        {
            "Mean (daily)": [port.mean()],
            "Std (daily)": [port.std()],
            "Ann. vol": [port.std() * np.sqrt(252)],
            "Skewness": [stats.skew(port)],
            "Excess kurtosis": [stats.kurtosis(port)],
            "JB p-value": [stats.jarque_bera(port)[1]],
            "Ljung-Box p (r, 10 lags)": [lb_p(port)],
            "Ljung-Box p (r^2, 10 lags)": [lb_p(port**2)],
        }
    ).T
    desc.columns = ["Full sample"]
    print("
Descriptive statistics:
", desc)
    desc.to_csv("outputs/descriptive_stats.csv")

    fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    ax[0].plot(port.index, port.values, lw=0.5)
    ax[0].set_title("60:40 portfolio daily log return")
    ax[1].plot(port.index, port.rolling(21).std() * np.sqrt(252), lw=0.8)
    ax[1].set_title("21-day rolling annualised volatility")
    for a in ax:
        a.axvline(val_dates[0], color="k", ls="--", lw=0.8)
        a.axvline(test_dates[0], color="r", ls="--", lw=0.8)
    plt.tight_layout()
    plt.savefig("figures/fig1_returns_volatility.png", dpi=150)
    plt.close()

    # 2. Covariance forecasters & simple baselines
    R = raw[["SPY_ret", "IEF_ret"]].copy()
    COV = {}
    t0 = time.time()
    for w_ in CFG["ROLL"]:
        COV[f"rolling_{w_}"] = rolling_covariance(R, w_)
    for l_ in CFG["EWMA"]:
        COV[f"ewma_{l_:.2f}"] = ewma_covariance(R, l_)
    for w_ in CFG["LW"]:
        COV[f"ledoit_wolf_{w_}"] = ledoit_wolf_covariance(R, w_)
    for a_, b_ in CFG["DCC"]:
        COV[f"dcc_a{a_:.2f}_b{b_:.2f}"] = dcc_garch_covariance(
            R, a_, b_, CFG["DCC_MIN_WINDOW"], CFG["REFIT"]
        )
    print(f"
{len(COV)} covariance candidates built in {time.time() - t0:.0f}s")
    gl = pd.DataFrame(GARCH_LOG)
    print(f"GARCH refits: {len(gl)} | non-converged: {int((~gl.garch_converged).sum())}")

    SIGMA = {k: portfolio_sigma(v) for k, v in COV.items()}
    for k, s in SIGMA.items():
        seg = s.iloc[I_VAL0:]
        assert seg.notna().all() and (seg > 0).all(), f"{k}: invalid sigma in evaluation period"

    HS = {f"hs_{w_}": historical_simulation(loss, w_) for w_ in CFG["HS"]}
    SIGMA["static_normal"] = static_normal_sigma(port)
    for k, d in HS.items():
        assert d.iloc[I_VAL0:].notna().all().all() and (d.iloc[I_VAL0:] > 0).all().all()
    assert SIGMA["static_normal"].iloc[I_VAL0:].notna().all()
    print("Baselines ready:", list(HS) + ["static_normal"])

    # 3. Exploratory full-sample HMM fit (descriptive only)
    Xall = R.to_numpy(float) * 100.0
    rows = []
    m_expl = None
    for K, zero in [(2, True), (2, False), (3, True)]:
        m, info = fit_hmm_robust(Xall, K, zero)
        npar = (K - 1) + K * (K - 1) + K * 3 + (0 if zero else K * 2)
        ll = m.score(Xall)
        n = len(Xall)
        rows.append(
            dict(
                model=f"K={K}, {'zero' if zero else 'free'} mean",
                status=info["status"],
                converged=info["converged"],
                n_iter=info["n_iter"],
                loglik=ll,
                n_params=npar,
                AIC=-2 * ll + 2 * npar,
                BIC=-2 * ll + npar * np.log(n),
                min_persistence=info["min_persist"],
                vol_ratio=info["vol_ratio"],
            )
        )
        if (K, zero) == (2, True):
            m_expl = m
    ic = pd.DataFrame(rows)
    ic.to_csv("outputs/hmm_full_sample_ic.csv", index=False)

    cov_ = np.asarray(m_expl.covars_)
    vol = np.sqrt(np.stack([np.diag(c) for c in cov_]))
    corr = [c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]) for c in cov_]
    A = m_expl.transmat_
    expl = pd.DataFrame(
        {
            "SPY vol (daily %)": vol[:, 0],
            "IEF vol (daily %)": vol[:, 1],
            "SPY-IEF corr": corr,
            "Persistence p_kk": np.diag(A),
            "Expected duration (days)": 1 / (1 - np.diag(A)),
            "Occupancy (Viterbi)": np.bincount(m_expl.predict(Xall), minlength=2) / len(Xall),
        },
        index=["State 0 (low-vol)", "State 1 (high-vol)"],
    )
    expl.to_csv("outputs/hmm_full_sample_regimes.csv")

    smooth = pd.Series(m_expl.predict_proba(Xall)[:, 1], index=dates)
    lab = pd.DataFrame(
        {
            "mean P(high-vol state)": smooth.groupby(raw["period"]).mean(),
            "days": raw["period"].value_counts(),
        }
    )
    lab.to_csv("outputs/hmm_full_sample_vs_period_labels.csv")

    # 4. Validation: HMM walk-forward & model selection
    Xn = R.to_numpy(float)
    WF_VAL, HMM_LOG_VAL = {}, {}
    t0 = time.time()
    for name, (K, zero) in HMM_CANDS.items():
        WF_VAL[name], HMM_LOG_VAL[name] = walk_forward_hmm(Xn, dates, I_VAL0, I_TEST0, K, zero)
        lg = HMM_LOG_VAL[name]
        print(
            f"{name}: {len(lg)} refits | status counts: {lg.status.value_counts().to_dict()} | "
            f"converged (chosen fit): {int(lg.converged.sum())}/{len(lg)} | {time.time() - t0:.0f}s"
        )

    VAL = {}
    for k, s in SIGMA.items():
        VAL[k] = normal_var_es(s.loc[val_dates])
    for k, d in HS.items():
        VAL[k] = d.loc[val_dates]
    for name, res in WF_VAL.items():
        VAL[name + "_normal"] = normal_var_es(hmm_sigma(res))
        VAL[name + "_mix"] = mixture_var_es(*hmm_mixture_inputs(res)).set_index(res["index"])

    val_rows, val_scores = [], {}
    for name, fc in VAL.items():
        fc = fc.copy()
        fc.index = val_dates
        r, sc = evaluate(fc, loss, val_dates, name)
        r["family"] = family(name)
        val_rows.append(r)
        val_scores[name] = sc
    VALM = pd.concat(val_rows, ignore_index=True)
    VALM.to_csv("outputs/validation_metrics_all_candidates.csv", index=False)

    acc_share = pd.Series(
        {nm: float((HMM_LOG_VAL[nm].status == "accepted").mean()) for nm in HMM_CANDS},
        name="share_of_refits_accepted",
    )
    INELIGIBLE = {nm + "_normal" for nm, v in acc_share.items() if v < 0.90}
    acc_share.to_csv("outputs/hmm_candidate_acceptance_validation.csv")
    print("Ineligible HMM candidates:", sorted(INELIGIBLE) or "none")

    sel = VALM[~VALM.model.str.endswith("_mix") & ~VALM.model.isin(INELIGIBLE)].copy()
    sel["QL_rank"] = sel.groupby(["family", "level"])["QL"].rank(method="average")
    sel["FZ_rank"] = sel.groupby(["family", "level"])["FZ0"].rank(method="average")
    agg = (
        sel.groupby(["family", "model"])
        .agg(
            avg_rank=("QL_rank", "mean"),
            avg_rank_fz=("FZ_rank", "mean"),
            avg_FZ0=("FZ0", "mean"),
            avg_QL=("QL", "mean"),
        )
        .reset_index()
    )
    agg["composite_rank"] = (agg["avg_rank"] + agg["avg_rank_fz"]) / 2
    agg = agg.sort_values(["family", "composite_rank", "avg_FZ0", "model"]).reset_index(drop=True)
    SELECTED = agg.groupby("family").head(1).set_index("family")["model"].to_dict()
    print("
SELECTED ON VALIDATION:", SELECTED)
    agg.to_csv("outputs/validation_selection_ranking.csv", index=False)
    pd.Series(SELECTED).to_csv("outputs/selected_models.csv", header=["model"])

    blk = []
    for name in SELECTED.values():
        fc = VAL[name].copy()
        fc.index = val_dates
        for a in ALPHAS:
            k = int(a * 100)
            b = (loss.loc[val_dates].to_numpy() > fc[f"VaR_{k}"].to_numpy()).astype(int)
            for i in range(5):
                blk.append(
                    dict(model=name, level=k, block=i + 1, rate=b[i * 250 : (i + 1) * 250].mean())
                )
    blk = pd.DataFrame(blk).pivot_table(index=["model", "level"], columns="block", values="rate")
    blk.to_csv("outputs/validation_block_breach_rates.csv")

    # 5. Look-ahead unit tests
    chk = perturb_test(R, loss, dates, I_TEST0 + 120)
    for k, (same, changed) in chk.items():
        print(f"{k:16s} unaffected up to and including day t: {same} | reacts afterwards: {changed}")
    assert all(s for s, _ in chk.values()), "LOOK-AHEAD DETECTED"
    print("No look-ahead detected.")

    # 6. Final out-of-sample test (models frozen)
    HMM_SEL = SELECTED["HMM"].replace("_normal", "")
    K_sel, zero_sel = HMM_CANDS[HMM_SEL]
    t0 = time.time()
    WF_TEST, HMM_LOG_TEST = walk_forward_hmm(Xn, dates, I_TEST0, N, K_sel, zero_sel)
    print(
        f"
Selected HMM: {HMM_SEL} | test refits: {len(HMM_LOG_TEST)} | "
        f"status: {HMM_LOG_TEST.status.value_counts().to_dict()} | {time.time() - t0:.0f}s"
    )
    assert (HMM_LOG_TEST["window_end"] < HMM_LOG_TEST["refit_date"]).all()

    LABEL = {
        "Rolling": "Rolling",
        "EWMA": "EWMA",
        "Ledoit-Wolf": "Ledoit-Wolf",
        "DCC-GARCH": "DCC-GARCH",
        "Historical simulation": "HistSim",
        "Static Normal": "StaticNormal",
        "HMM": "HMM",
    }
    PRIMARY = {LABEL[f]: m for f, m in SELECTED.items()}
    sig_test = {}
    for lab_, nm in PRIMARY.items():
        if nm.startswith("hs_"):
            continue
        sig_test[lab_] = hmm_sigma(WF_TEST) if lab_ == "HMM" else SIGMA[nm].loc[test_dates]
        assert sig_test[lab_].index.equals(test_dates)

    TEST = {}
    for lab_, nm in PRIMARY.items():
        TEST[lab_] = (
            HS[nm].loc[test_dates] if nm.startswith("hs_") else normal_var_es(sig_test[lab_])
        )
    mix = mixture_var_es(*hmm_mixture_inputs(WF_TEST))
    mix.index = test_dates
    TEST["HMM-mixture"] = mix

    NU = {}
    for lab_ in sig_test:
        nm = PRIMARY[lab_]
        sig_val = hmm_sigma(WF_VAL[HMM_SEL]) if lab_ == "HMM" else SIGMA[nm].loc[val_dates]
        NU[lab_] = fit_nu((port.loc[val_dates] / sig_val).to_numpy())
        TEST[lab_ + "-t"] = t_var_es(sig_test[lab_], NU[lab_])
    for k in TEST:
        TEST[k].index = test_dates
    print("Student-t degrees of freedom (validation):", {k: round(v, 2) for k, v in NU.items()})

    test_rows, test_scores = [], {}
    for name, fc in TEST.items():
        r, sc = evaluate(fc, loss, test_dates, name)
        test_rows.append(r)
        test_scores[name] = sc
    TESTM = pd.concat(test_rows, ignore_index=True)
    TESTM.to_csv("outputs/test_metrics.csv", index=False)
    PRIM_ORDER = list(PRIMARY) + ["HMM-mixture"]

    for lvl in (95, 99):
        print(f"
=== TEST, {lvl}% ===")
        print(
            TESTM[(TESTM.level == lvl) & TESTM.model.isin(PRIM_ORDER)]
            .set_index("model")
            .loc[PRIM_ORDER][
                [
                    "breaches",
                    "rate",
                    "Kupiec_p",
                    "IND_p",
                    "CC_p",
                    "QL",
                    "FZ0",
                    "mean_VaR",
                    "ES_excess_mean",
                    "ES_test_p",
                ]
            ]
            .round(5)
        )

    # Validation vs test stability
    VT = []
    for lab_, nm in PRIMARY.items():
        v = VALM[VALM.model == nm]
        t = TESTM[TESTM.model == lab_]
        for lvl in (95, 99):
            a, b = v[v.level == lvl].iloc[0], t[t.level == lvl].iloc[0]
            VT.append(
                dict(
                    model=lab_,
                    level=lvl,
                    rate_val=a.rate,
                    rate_test=b.rate,
                    Kupiec_p_val=a.Kupiec_p,
                    Kupiec_p_test=b.Kupiec_p,
                    QL_val=a.QL,
                    QL_test=b.QL,
                    FZ0_val=a.FZ0,
                    FZ0_test=b.FZ0,
                )
            )
    VT = pd.DataFrame(VT)
    VT.to_csv("outputs/validation_vs_test.csv", index=False)

    # Diebold-Mariano tests
    dm_rows = []
    for ref in ["HMM", "HMM-mixture"]:
        for other in [m for m in PRIM_ORDER if m != ref]:
            for lvl in (95, 99):
                for sc in ["QL", "FZ0"]:
                    d = test_scores[ref][lvl][sc] - test_scores[other][lvl][sc]
                    st, p = dm_test(d.to_numpy())
                    dm_rows.append(
                        dict(
                            reference=ref,
                            competitor=other,
                            level=lvl,
                            score=sc,
                            mean_diff=d.mean(),
                            DM_stat=st,
                            p_value=p,
                        )
                    )
    DM = pd.DataFrame(dm_rows)
    DM.to_csv("outputs/dm_tests.csv", index=False)

    # Stress-period breaches
    per = raw["period"].loc[test_dates]
    rows = []
    for name in PRIM_ORDER:
        fc = TEST[name]
        for a in ALPHAS:
            k = int(a * 100)
            b = (loss.loc[test_dates] > fc[f"VaR_{k}"]).astype(int)
            for p_, g in b.groupby(per):
                rows.append(
                    dict(
                        model=name,
                        level=k,
                        period=p_,
                        days=len(g),
                        breaches=int(g.sum()),
                        rate=g.mean(),
                        expected=1 - a,
                    )
                )
    STRESS = pd.DataFrame(rows)
    STRESS.to_csv("outputs/stress_period_breaches.csv", index=False)

    # Residual diagnostics
    rd = []
    for seg, dd in [("validation", val_dates), ("test", test_dates)]:
        for lab_ in sig_test:
            sg = (
                hmm_sigma(WF_VAL[HMM_SEL])
                if (lab_ == "HMM" and seg == "validation")
                else SIGMA[PRIMARY[lab_]].loc[dd]
                if lab_ != "HMM"
                else sig_test[lab_]
            )
            z = (port.loc[dd] / sg).to_numpy()
            rd.append(
                dict(
                    segment=seg,
                    model=lab_,
                    mean=z.mean(),
                    std=z.std(ddof=1),
                    skew=stats.skew(z),
                    excess_kurt=stats.kurtosis(z),
                    JB_p=stats.jarque_bera(z)[1],
                    LB_z_p=lb_p(z),
                    LB_z2_p=lb_p(z**2),
                    share_below_neg1_645=(z < -1.645).mean(),
                    share_below_neg2_326=(z < -2.326).mean(),
                )
            )
    RES = pd.DataFrame(rd)
    RES.to_csv("outputs/residual_diagnostics.csv", index=False)

    # HMM convergence summary
    CS = pd.DataFrame(
        [
            conv_summary(HMM_LOG_VAL[HMM_SEL], f"validation ({HMM_SEL})"),
            conv_summary(HMM_LOG_TEST, f"test ({HMM_SEL})"),
        ]
        + [
            conv_summary(HMM_LOG_VAL[k], f"validation ({k})")
            for k in HMM_CANDS
            if k != HMM_SEL
        ]
    )
    CS.to_csv("outputs/hmm_convergence_summary.csv", index=False)
    pd.concat(
        [HMM_LOG_VAL[HMM_SEL].assign(segment="validation"), HMM_LOG_TEST.assign(segment="test")]
    ).to_csv("outputs/hmm_refit_log_selected.csv", index=False)

    # 7. Figures
    SHOW = ["Rolling", "EWMA", "DCC-GARCH", "HMM"]
    for lvl in (95, 99):
        fig, axes = plt.subplots(len(SHOW), 1, figsize=(14, 3.0 * len(SHOW)), sharex=True)
        for ax, name in zip(axes, SHOW):
            v = TEST[name][f"VaR_{lvl}"]
            L = loss.loc[test_dates]
            br = L > v
            ax.plot(test_dates, L, lw=0.5, label="Realised loss")
            ax.plot(test_dates, v, lw=0.9, label=f"{lvl}% VaR")
            ax.scatter(test_dates[br.to_numpy()], L[br], s=8, c="r", label="Breach")
            ax.set_title(
                f"{name}: {int(br.sum())} breaches ({br.mean():.2%}; expected {1 - lvl / 100:.0%})"
            )
            ax.legend(loc="upper right", ncol=3, fontsize=8)
        plt.tight_layout()
        plt.savefig(f"figures/fig2_var_breaches_{lvl}.png", dpi=150)
        plt.close()

    Ph = pd.Series(WF_TEST["P"][:, -1], index=test_dates)
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(test_dates, Ph, lw=0.7, label="P(high-variance state), one-step-ahead")
    ax2 = ax.twinx()
    ax2.plot(
        test_dates,
        port.rolling(21).std().loc[test_dates] * np.sqrt(252),
        color="k",
        lw=0.7,
        alpha=0.6,
    )
    ax.set_ylabel("Probability")
    ax2.set_ylabel("21-day realised vol (ann.)")
    ax.set_title(f"{HMM_SEL}: predicted high-variance-state probability (test)")
    plt.tight_layout()
    plt.savefig("figures/fig3_hmm_state_probability.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, lvl in zip(axes, (95, 99)):
        s = (
            TESTM[(TESTM.level == lvl) & TESTM.model.isin(PRIM_ORDER)]
            .set_index("model")
            .loc[PRIM_ORDER]
        )
        ax.bar(s.index, s.rate * 100)
        ax.axhline((100 - lvl), color="r", ls="--", label="Nominal")
        ax.set_title(f"Test breach rate, {lvl}% VaR (%)")
        ax.tick_params(axis="x", rotation=40)
        ax.legend()
    plt.tight_layout()
    plt.savefig("figures/fig4_breach_rates.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, len(sig_test), figsize=(3.2 * len(sig_test), 3.4))
    for ax, lab_ in zip(np.atleast_1d(axes), sig_test):
        z = np.sort((port.loc[test_dates] / sig_test[lab_]).to_numpy())
        q = norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
        ax.scatter(q, z, s=3)
        ax.plot([-4, 4], [-4, 4], "r-", lw=0.8)
        ax.set_title(lab_, fontsize=9)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-8, 6)
    plt.suptitle("QQ plots of standardised test returns vs N(0,1)", y=1.02)
    plt.tight_layout()
    plt.savefig("figures/fig5_qq_standardised.png", dpi=150, bbox_inches="tight")
    plt.close()

    lg = pd.concat(
        [HMM_LOG_VAL[HMM_SEL].assign(seg="validation"), HMM_LOG_TEST.assign(seg="test")]
    ).reset_index(drop=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].plot(lg.refit_date, lg.min_persist)
    ax[0].axhline(CFG["HMM_MIN_PERSIST"], color="r", ls="--")
    ax[0].set_title("Minimum state persistence p_kk")
    ax[1].plot(lg.refit_date, lg.vol_ratio)
    ax[1].axhline(CFG["HMM_MIN_VOLRATIO"], color="r", ls="--")
    ax[1].set_title("Variance ratio of adjacent states")
    ax[2].plot(lg.refit_date, lg.n_iter)
    ax[2].axhline(CFG["HMM_MAXITER"], color="r", ls="--")
    ax[2].set_title("EM iterations (red = max)")
    plt.tight_layout()
    plt.savefig("figures/fig6_hmm_refit_diagnostics.png", dpi=150)
    plt.close()

    # 8. Export report tables
    tables = {
        "Table 1 – Data split": split,
        "Table 2 – Descriptive statistics": desc.reset_index(),
        "Table 3 – Validation selection ranking": agg,
        "Table 4 – Test results (primary models, 95% and 99%)": TESTM[
            TESTM.model.isin(PRIM_ORDER)
        ].sort_values(["level", "model"]),
        "Table 5 – Student-t robustness (test)": TESTM[
            TESTM.model.str.endswith("-t")
        ].sort_values(["level", "model"]),
        "Table 6 – Validation vs test": VT,
        "Table 7 – Diebold-Mariano tests": DM,
        "Table 8 – Stress-period breach rates": STRESS,
        "Table 9 – Residual diagnostics": RES,
        "Table 10 – HMM convergence summary": CS,
        "Table 11 – Full-sample HMM information criteria": ic,
    }
    with open("outputs/report_tables.md", "w", encoding="utf-8") as f:
        for title, df in tables.items():
            f.write(f"\n### {title}\n\n{df.to_markdown(floatfmt='.4g', index=False)}\n")

    print("\nWritten: outputs/report_tables.md (+ CSVs in outputs/, figures in figures/)")
    print("Selected models:", SELECTED, "| HMM candidate:", HMM_SEL)


if __name__ == "__main__":
    main()
