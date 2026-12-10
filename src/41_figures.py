#!/usr/bin/env python3
"""Figures and key numbers for the methylation probe-failure paper, from the arrays and result files
written by stages 1-2.  Usage: 41_figures.py DATA_DIR OUT_DIR
Writes OUT_DIR/fig1_mechanism, fig2_imputation, fig3_cdkn2a (.pdf, .png) and OUT_DIR/numbers.txt."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ddir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
PROJ = ["TCGA-HNSC", "TCGA-LUSC"]; LAB = {"TCGA-HNSC": "Head and neck (HNSC)", "TCGA-LUSC": "Lung squamous (LUSC)"}
STATES = ["deep loss", "loss", "neutral", "gain", "amplification"]
COL = {"TCGA-HNSC": "#0072B2", "TCGA-LUSC": "#D55E00"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
num = []


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig); print("wrote", name, flush=True)


# ---------------------------------------------------------------- Figure 1: mechanism
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for j, p in enumerate(PROJ):
    d = os.path.join(ddir, p, "arrays")
    keep = pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t").ok.values.astype(bool)
    st = np.load(os.path.join(d, "hmm1_state.npy")); usep = (st >= 0).all(0); st = st[:, usep]
    miss = np.isnan(np.load(os.path.join(d, "beta.npy"), mmap_mode="r")[keep][:, usep])
    cn = np.asarray(np.load(os.path.join(d, "cn.npy"), mmap_mode="r")[keep][:, usep], np.float32)
    N = st.shape[0]
    rates = []
    for s in range(5):
        k = st == s; n = k.sum(1); r = (miss & k).sum(1) / np.maximum(n, 1)
        rates.append(r[n > 200])
        num.append(f"{p} state {STATES[s]}: tumors {int((n > 200).sum())}, median probes {np.median(n):.0f}, "
                   f"median missing {np.median(r[n > 200]) if (n > 200).any() else float('nan'):.4f}")
    pos = np.arange(5) + (j - 0.5) * 0.36
    bp = ax[0].boxplot([np.maximum(r, 1e-4) for r in rates], positions=pos, widths=0.3, showfliers=False,
                       patch_artist=True, medianprops=dict(color="k"))
    for b in bp["boxes"]:
        b.set_facecolor(COL[p]); b.set_alpha(0.55)
    ax[0].plot([], [], "s", color=COL[p], alpha=0.55, label=LAB[p])
    ok = np.isfinite(cn); v = cn[ok]; mm = miss[ok]
    q = np.unique(np.quantile(v, np.linspace(0, 1, 21)))
    mids, rr = [], []
    for a_, b_ in zip(q[:-1], q[1:]):
        s_ = (v >= a_) & (v <= b_); mids.append(np.median(v[s_])); rr.append(mm[s_].mean())
    if not rr:
        num.append(f"{p}: copy-number values constant; panel b skipped"); continue
    ax[1].plot(mids, np.array(rr) * 100, "o-", ms=3, color=COL[p], label=LAB[p])
    num.append(f"{p}: missing by SNP6 vigintile from {rr[0]:.4f} (most deleted, median log2 {mids[0]:+.2f}) to "
               f"{rr[-1]:.4f} (most gained, {mids[-1]:+.2f}); tumors {N}, probes {st.shape[1]}, overall missing {miss.mean():.4f}")
    del miss, cn, st
ax[0].set_yscale("log"); ax[0].set_xticks(range(5)); ax[0].set_xticklabels(STATES, rotation=20, fontsize=8)
ax[0].set_ylabel("Share of probes missing (per tumor)"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("a  By hidden copy-number state (HMM)", loc="left", fontsize=9)
ax[1].axvline(0, color="k", lw=0.5); ax[1].set_xlabel("SNP-array copy number (segment log2 ratio)")
ax[1].set_ylabel("Missing (%)"); ax[1].legend(frameon=False, fontsize=7)
ax[1].set_title("b  By SNP-array copy number (not used in fitting)", loc="left", fontsize=9)
save(fig, "fig1_mechanism")

# ---------------------------------------------------------------- Figure 2: imputation validation
order = ["probe mean", "k-nearest tumors", "neighbouring CpGs", "raw IDAT beta", "proposed, no copy number",
         "proposed (copy number + IDAT)"]
short = ["Probe mean", "k-nearest\ntumors", "Neighbouring\nCpGs", "Raw IDAT\nbeta", "Proposed,\nno CN", "Proposed"]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
for j, p in enumerate(PROJ):
    v = pd.read_csv(os.path.join(ddir, "results", f"impute2_{p}_validation.csv")).set_index("method").loc[order]
    x = np.arange(len(order)) + (j - 0.5) * 0.38
    ax[0].bar(x, v.mae, 0.36, color=COL[p], label=LAB[p])
    ax[1].bar(x, v.bias, 0.36, color=COL[p], label=LAB[p])
    for m in order:
        num.append(f"{p} masked validation {m}: MAE {v.loc[m, 'mae']:.4f}, RMSE {v.loc[m, 'rmse']:.4f}, bias {v.loc[m, 'bias']:+.4f}, "
                   f"MAE loss {v.loc[m, 'mae_loss']:.4f}, MAE neutral {v.loc[m, 'mae_neutral']:.4f}")
    best_std = v.loc[order[:4], "mae"].min()
    num.append(f"{p}: proposed MAE {v.loc[order[-1], 'mae']:.4f} vs best standard {best_std:.4f} "
               f"({100 * (1 - v.loc[order[-1], 'mae'] / best_std):.0f}% lower)")
for k in (0, 1):
    ax[k].set_xticks(range(len(order))); ax[k].set_xticklabels(short, fontsize=7)
ax[0].set_ylabel("Mean absolute error (beta)"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("a  Error on hidden low-intensity values", loc="left", fontsize=9)
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_ylabel("Mean error (beta)")
ax[1].set_title("b  Bias", loc="left", fontsize=9)
save(fig, "fig2_imputation")

# ---------------------------------------------------------------- Figure 3: CDKN2A
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
rng = np.random.default_rng(100)
for j, p in enumerate(PROJ):
    t = pd.read_csv(os.path.join(ddir, "results", f"impute2_{p}_tumors.csv"))
    l = t.cdkn2a_loss.astype(bool)
    for k, (grp, name) in enumerate(((l, "loss at CDKN2A"), (~l, "no loss"))):
        y = 100 * t.cdkn2a_missing[grp].values; xx = j * 2.4 + k + rng.uniform(-0.15, 0.15, y.size)
        ax[0].scatter(xx, y, s=6, alpha=0.5, color=COL[p] if k == 0 else "0.6", lw=0)
        ax[0].plot([j * 2.4 + k - 0.25, j * 2.4 + k + 0.25], [y.mean()] * 2, color="k", lw=1.5)
    num.append(f"{p} CDKN2A: loss tumors {int(l.sum())} of {len(t)}; mean missing {t.cdkn2a_missing[l].mean():.4f} vs "
               f"{t.cdkn2a_missing[~l].mean():.4f}; ratio {t.cdkn2a_missing[l].mean() / t.cdkn2a_missing[~l].mean():.1f}")
    tl = t[l & t.cdkn2a_cc.notna()]
    ax[1].scatter(tl.cdkn2a_cc, tl.cdkn2a_imp, s=8, alpha=0.6, color=COL[p], label=LAB[p], lw=0)
    ch = tl.cdkn2a_imp - tl.cdkn2a_cc
    num.append(f"{p} CDKN2A loss tumors: complete case {tl.cdkn2a_cc.mean():.4f}, imputed {tl.cdkn2a_imp.mean():.4f}; "
               f"per-tumor change median {ch.median():+.4f}, 90th pct {ch.quantile(0.9):+.4f}, max {ch.max():+.4f}; "
               f"tumors changed by >0.05: {int((ch.abs() > 0.05).sum())}")
    num.append(f"{p} loss-minus-neutral mean beta: complete case median {t.d_cc.median():+.4f}, imputed {t.d_imp.median():+.4f}; "
               f"loss-region missing median {t.miss_loss.median():.4f}")
ax[0].set_xticks([0, 1, 2.4, 3.4]); ax[0].set_xticklabels(["HNSC\nloss", "HNSC\nno loss", "LUSC\nloss", "LUSC\nno loss"], fontsize=7)
ax[0].set_ylabel("CDKN2A probes missing (%)"); ax[0].set_title("a  Missingness at CDKN2A (9p21)", loc="left", fontsize=9)
lim = [0, max(ax[1].get_xlim()[1], ax[1].get_ylim()[1])]
ax[1].plot(lim, lim, color="k", lw=0.6, ls=":"); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel("Mean CDKN2A beta, complete case"); ax[1].set_ylabel("Mean CDKN2A beta, imputed")
ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("b  Tumors with a loss at CDKN2A", loc="left", fontsize=9)
save(fig, "fig3_cdkn2a")
open(os.path.join(out, "numbers.txt"), "w").write("\n".join(num) + "\n")
print("\n".join(num))
