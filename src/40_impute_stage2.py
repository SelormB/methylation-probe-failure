#!/usr/bin/env python3
"""
Stage 2: impute missing 450K beta values using the raw IDAT signal and the stage-1 copy-number states,
and test every method against known values under a realistic (intensity-driven) masking.

Why this can work: a failed probe has no GDC beta, but its IDAT still has a (noisy) raw beta and a
total intensity. Probe failure is driven by intensity (and through it by copy number), which is
observed, so given intensity, raw beta and copy-number state the missing beta is recoverable.

Proposed estimator (per tumor n, probe p, on the M-value scale m = log2(b / (1 - b))):
  prior        m_np ~ N(mu_p + gamma[type, state_np], tau_p^2)       probe mean/SD across tumors,
                                                                      shift by hidden copy-number state
  measurement  r_np | m_np ~ N(a_c + b_c m_np, s_c^2)                 r = raw IDAT M-value; c = cell
                                                                      (probe type x intensity bin)
  imputation   posterior mean of m_np (normal-normal), back to beta
All parameters are fitted on observed, unmasked probes only. Ablation: gamma = 0 (no copy-number term).

Comparators: probe mean; k-nearest tumors (k = 10, correlation on M-values); neighbouring CpGs in the
same tumor (mean of the nearest observed probe on each side within 1 kb, else probe mean); the raw IDAT
beta used directly.

Masking validation: in every tumor, among observed probes, those in the lowest 5% of total intensity
are hidden with probability 0.5 (failures concentrate at low intensity). Errors are computed against
the hidden GDC betas, overall and by copy-number state.
Downstream: mean beta in loss vs neutral regions, and CDKN2A (chr9p21) beta in tumors with a loss
there, complete case vs proposed imputation of the real missing values.
Usage: 40_impute_stage2.py DATA_DIR PROJECT
"""
import os, sys, time
import numpy as np, pandas as pd

ddir, proj = sys.argv[1], sys.argv[2]
d = os.path.join(ddir, proj, "arrays")
rng = np.random.default_rng(100)
EPS = 1e-3
NAMES = ["deep loss", "loss", "neutral", "gain", "amplification"]


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def to_m(b):
    b = np.clip(b, EPS, 1 - EPS); return np.log2(b / (1 - b))


def to_b(m):
    return 1.0 / (1.0 + 2.0 ** (-m))


S = pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t"); keep = S.ok.values.astype(bool)
pr = pd.read_csv(os.path.join(d, "probes.tsv.gz"), sep="\t")
state = np.load(os.path.join(d, "hmm1_state.npy"))                       # -1 = probe not modelled
usep = (state >= 0).all(0)
beta = np.asarray(np.load(os.path.join(d, "beta.npy"), mmap_mode="r")[keep][:, usep], np.float32)
braw = np.asarray(np.load(os.path.join(d, "braw.npy"), mmap_mode="r")[keep][:, usep], np.float32)
logI = np.asarray(np.load(os.path.join(d, "logI.npy"), mmap_mode="r")[keep][:, usep], np.float32)
state = state[:, usep].astype(np.int8); pr = pr[usep].reset_index(drop=True)
N, P = beta.shape
typ = pr.address_B.notna().values.astype(np.int8)                       # 1 = type I, 0 = type II
say(f"{proj}: {N} tumors x {P} probes; real missing {np.isnan(beta).mean():.3%}")

# ---------------------------------------------------------------- masking (intensity-driven)
obs = np.isfinite(beta) & np.isfinite(braw)
q05 = np.nanquantile(np.where(obs, logI, np.nan), 0.05, axis=1)[:, None]
mask = obs & (logI <= q05) & (rng.uniform(size=beta.shape) < 0.5)
train = obs & ~mask
say(f"masked {mask.sum():,} observed values ({mask.mean():.2%} of cells) for validation")

M = np.where(train, to_m(beta), np.nan).astype(np.float32)
R = to_m(braw).astype(np.float32)


def fit_impute(train, use_state=True):
    """Fit the prior and measurement model on `train` cells; return posterior-mean M-values for all cells."""
    Mt = np.where(train, to_m(beta), np.nan).astype(np.float32)
    mu = np.nanmean(Mt, 0); tau2 = np.maximum(np.nanvar(Mt, 0), 0.05)
    mu = np.where(np.isfinite(mu), mu, 0.0); tau2 = np.where(np.isfinite(tau2), tau2, 4.0)
    gam = np.zeros((2, 5))
    if use_state:
        resid = Mt - mu
        for t in (0, 1):
            for s in range(5):
                c = train & (state == s) & (typ[None] == t)
                gam[t, s] = np.nanmean(resid[c]) if c.sum() > 1000 else 0.0
    pm = mu[None] + gam[typ[None].repeat(N, 0), np.clip(state, 0, 4)]
    # measurement model by (type, intensity bin): r = a + b m + e
    edges = np.nanquantile(logI[train], np.linspace(0, 1, 21)); edges[0], edges[-1] = -np.inf, np.inf
    ib = np.clip(np.searchsorted(edges, logI, side="right") - 1, 0, 19)
    a = np.zeros((2, 20)); b = np.ones((2, 20)); s2 = np.ones((2, 20))
    for t in (0, 1):
        for k in range(20):
            c = train & (ib == k) & (typ[None] == t)
            if c.sum() < 500:
                continue
            x, y = Mt[c], R[c]
            if x.size > 2_000_000:
                j = rng.choice(x.size, 2_000_000, replace=False); x, y = x[j], y[j]
            bb, aa = np.polyfit(x, y, 1); a[t, k], b[t, k] = aa, bb
            s2[t, k] = max(np.var(y - (aa + bb * x)), 1e-3)
    T = typ[None].repeat(N, 0)
    A, B, S2 = a[T, ib], b[T, ib], s2[T, ib]
    prec = 1.0 / tau2[None] + B * B / S2
    post = (pm / tau2[None] + B * (R - A) / S2) / prec
    return post.astype(np.float32), gam, (a, b, s2)


say("fitting proposed model (with copy-number state)")
post, gam, meas = fit_impute(train, True)
say("fitting ablation (no copy-number state)")
post0, _, _ = fit_impute(train, False)

# comparators
mu_p = np.nanmean(M, 0); mu_p = np.where(np.isfinite(mu_p), mu_p, 0.0)
Mf = np.where(np.isfinite(M), M, mu_p[None])
Z = (Mf - Mf.mean(1, keepdims=True)) / (Mf.std(1, keepdims=True) + 1e-6)
C = (Z @ Z.T) / P; np.fill_diagonal(C, -np.inf)
nb = np.argsort(-C, 1)[:, :10]
knn = np.empty_like(M)
for n in range(N):
    V = M[nb[n]]; w = np.isfinite(V)
    s = np.where(w, V, 0).sum(0); c = w.sum(0)
    knn[n] = np.where(c > 0, s / np.maximum(c, 1), mu_p)
pos = pr.pos.values; chrn = pr.chrn.values
neigh = np.empty_like(M)
for n in range(N):
    v = pd.Series(M[n]); g = pd.Series(chrn)
    pp = pd.Series(np.where(np.isfinite(M[n]), pos, np.nan))
    lv, rv = v.groupby(g).ffill(), v.groupby(g).bfill()
    lp, rp = pp.groupby(g).ffill(), pp.groupby(g).bfill()
    okl = (pos - lp.values) <= 1000; okr = (rp.values - pos) <= 1000
    num = np.where(okl, lv.values, 0) + np.where(okr, rv.values, 0); den = okl.astype(int) + okr.astype(int)
    neigh[n] = np.where(den > 0, num / np.maximum(den, 1), mu_p)

methods = {"probe mean": np.broadcast_to(mu_p[None], M.shape), "k-nearest tumors": knn,
           "neighbouring CpGs": neigh, "raw IDAT beta": R, "proposed, no copy number": post0,
           "proposed (copy number + IDAT)": post}

# ---------------------------------------------------------------- validation on masked cells
truth = beta[mask]; st = state[mask]
rows = []
for name, Mi in methods.items():
    est = to_b(Mi[mask]); e = est - truth
    r = dict(method=name, rmse=np.sqrt(np.mean(e ** 2)), mae=np.mean(np.abs(e)), bias=np.mean(e))
    for s in range(5):
        k = st == s
        if k.sum() > 500:
            r[f"mae_{NAMES[s]}"] = np.mean(np.abs(e[k])); r[f"bias_{NAMES[s]}"] = np.mean(e[k])
    rows.append(r)
val = pd.DataFrame(rows)

# ---------------------------------------------------------------- downstream on the real missing values
real_miss = ~np.isfinite(beta)
B_cc = np.where(np.isfinite(beta), beta, np.nan)
fit_all, _, _ = fit_impute(np.isfinite(beta) & np.isfinite(braw), True)
B_imp = np.where(real_miss, to_b(fit_all), beta)
loss = (state == 1) | (state == 0); neut = state == 2
def region_mean(B, sel):
    return np.array([np.nanmean(B[n, sel[n]]) if sel[n].sum() > 100 else np.nan for n in range(N)])
d_cc = region_mean(B_cc, loss) - region_mean(B_cc, neut)
d_im = region_mean(B_imp, loss) - region_mean(B_imp, neut)
miss_loss = np.array([real_miss[n, loss[n]].mean() if loss[n].sum() > 100 else np.nan for n in range(N)])
cd = (chrn == 9) & (pos >= 21_967_752) & (pos <= 21_995_301)
cdk_loss = (state[:, cd] <= 1).mean(1) > 0.5
cc_cdk = np.nanmean(np.where(np.isfinite(beta[:, cd]), beta[:, cd], np.nan), 1)
im_cdk = B_imp[:, cd].mean(1)
mcdk = real_miss[:, cd].mean(1)

lines = [f"== {proj}: stage 2 imputation", f"tumors {N}, probes {P}, real missing {real_miss.mean():.3%}",
         f"masked for validation: {mask.sum():,} cells (lowest-5% intensity, p = 0.5)",
         "copy-number shift gamma (M-value; rows type II, type I; cols " + ", ".join(NAMES) + "):",
         np.array2string(gam, precision=3), "",
         "Masked-value validation (beta scale):", val.round(4).to_string(index=False), "",
         "Real missing values, downstream:",
         f"  missing rate in loss regions: median {np.nanmedian(miss_loss):.3%}",
         f"  loss-minus-neutral mean beta, complete case: median {np.nanmedian(d_cc):+.4f}; "
         f"with imputation: median {np.nanmedian(d_im):+.4f}; median per-tumor change "
         f"{np.nanmedian(d_im - d_cc):+.4f} (IQR {np.nanpercentile(d_im - d_cc, 25):+.4f} to {np.nanpercentile(d_im - d_cc, 75):+.4f})",
         f"  CDKN2A (chr9:21.97-22.00 Mb, {cd.sum()} probes): tumors with loss there {cdk_loss.sum()} of {N}; "
         f"missing share in those tumors {np.nanmean(mcdk[cdk_loss]) if cdk_loss.any() else float('nan'):.2%} vs others "
         f"{np.nanmean(mcdk[~cdk_loss]):.2%}",
         f"  CDKN2A mean beta in loss tumors: complete case {np.nanmean(cc_cdk[cdk_loss]) if cdk_loss.any() else float('nan'):.4f}, "
         f"imputed {np.nanmean(im_cdk[cdk_loss]) if cdk_loss.any() else float('nan'):.4f}"]
res_dir = os.path.join(ddir, "results"); os.makedirs(res_dir, exist_ok=True)
txt = "\n".join(lines); print(txt)
open(os.path.join(res_dir, f"impute2_{proj}.txt"), "w").write(txt + "\n")
val.to_csv(os.path.join(res_dir, f"impute2_{proj}_validation.csv"), index=False)
pd.DataFrame(dict(case=S.case.values[keep], miss_loss=miss_loss, d_cc=d_cc, d_imp=d_im, cdkn2a_loss=cdk_loss,
                  cdkn2a_missing=mcdk, cdkn2a_cc=cc_cdk, cdkn2a_imp=im_cdk)).to_csv(
    os.path.join(res_dir, f"impute2_{proj}_tumors.csv"), index=False)
np.save(os.path.join(d, "beta_imputed.npy"), np.where(real_miss, to_b(fit_all), beta).astype(np.float16))
say("done")
