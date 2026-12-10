#!/usr/bin/env python3
"""Phase 2 summary across every TCGA project that finished stages 1-2.
Usage: 42_pancancer_summary.py DATA_DIR OUT_DIR
Writes OUT_DIR/pancancer_summary.csv (one row per cancer), pancancer_loci.csv (tumor-suppressor loci),
pancancer_fig1_mechanism, pancancer_fig2_imputation, pancancer_fig3_loci (.pdf/.png) and numbers.txt."""
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ddir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
STATES = ["deep loss", "loss", "neutral", "gain", "amplification"]
# hg38 gene spans (GENCODE), chromosome, start, end
LOCI = {"CDKN2A": (9, 21_967_752, 21_995_301), "PTEN": (10, 87_863_625, 87_971_930),
        "RB1": (13, 48_303_747, 48_481_890), "SMAD4": (18, 51_030_213, 51_085_042)}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})


def lor(p, p0):
    return np.log((p / (1 - p)) / (p0 / (1 - p0))) if p > 0 and p0 > 0 else np.nan


rows, lrows = [], []
for res in sorted(glob.glob(os.path.join(ddir, "results", "impute2_TCGA-*_validation.csv"))):
    proj = os.path.basename(res).replace("impute2_", "").replace("_validation.csv", "")
    d = os.path.join(ddir, proj, "arrays")
    try:
        keep = pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t").ok.values.astype(bool)
        pr = pd.read_csv(os.path.join(d, "probes.tsv.gz"), sep="\t")
        st = np.load(os.path.join(d, "hmm1_state.npy")); usep = (st >= 0).all(0); st = st[:, usep]; pr = pr[usep]
        miss = np.isnan(np.load(os.path.join(d, "beta.npy"), mmap_mode="r")[keep][:, usep])
        cn = np.asarray(np.load(os.path.join(d, "cn.npy"), mmap_mode="r")[keep][:, usep], np.float32)
    except Exception as e:
        print("skip", proj, e, flush=True); continue
    N = st.shape[0]
    r = dict(cancer=proj.replace("TCGA-", ""), tumors=N, probes=st.shape[1], missing=miss.mean())
    med = {}
    for s in range(5):
        k = st == s; n = k.sum(1); rr = (miss & k).sum(1) / np.maximum(n, 1); ok = n > 200
        med[s] = np.median(rr[ok]) if ok.sum() >= 5 else np.nan
        r[f"miss_{STATES[s]}"] = med[s]; r[f"tumors_{STATES[s]}"] = int(ok.sum())
    for s in (0, 1, 3, 4):
        r[f"logOR_{STATES[s]}"] = lor(med[s], med[2])
    okc = np.isfinite(cn); v = cn[okc]; mm = miss[okc]
    lo, hi = np.quantile(v, [0.05, 0.95])
    r["miss_snp6_lowest5"] = mm[v <= lo].mean(); r["miss_snp6_highest5"] = mm[v >= hi].mean()
    r["snp6_ratio"] = r["miss_snp6_lowest5"] / max(r["miss_snp6_highest5"], 1e-9)
    val = pd.read_csv(res).set_index("method")
    r["mae_proposed"] = val.loc["proposed (copy number + IDAT)", "mae"]
    r["mae_no_cn"] = val.loc["proposed, no copy number", "mae"]
    r["mae_knn"] = val.loc["k-nearest tumors", "mae"]; r["mae_probe_mean"] = val.loc["probe mean", "mae"]
    r["mae_reduction_vs_knn"] = 1 - r["mae_proposed"] / r["mae_knn"]
    t = os.path.join(ddir, "results", f"impute2_{proj}_tumors.csv")
    if os.path.exists(t):
        tt = pd.read_csv(t); r["contrast_change_median"] = (tt.d_imp - tt.d_cc).median()
    rows.append(r)
    chrn, pos = pr.chrn.values, pr.pos.values
    for g, (c, a, b) in LOCI.items():
        ix = (chrn == c) & (pos >= a) & (pos <= b)
        if ix.sum() < 3:
            continue
        loss = (st[:, ix] <= 1).mean(1) > 0.5; mg = miss[:, ix].mean(1)
        lrows.append(dict(cancer=r["cancer"], locus=g, probes=int(ix.sum()), tumors_loss=int(loss.sum()),
                          miss_loss=mg[loss].mean() if loss.any() else np.nan, miss_other=mg[~loss].mean(),
                          ratio=(mg[loss].mean() / mg[~loss].mean()) if loss.any() and mg[~loss].mean() > 0 else np.nan))
    print("done", proj, N, flush=True)
    del miss, cn, st

S = pd.DataFrame(rows).sort_values("logOR_loss", ascending=False); L = pd.DataFrame(lrows)
S.to_csv(os.path.join(out, "pancancer_summary.csv"), index=False); L.to_csv(os.path.join(out, "pancancer_loci.csv"), index=False)

# Figure 1: log odds ratio of missingness by state, per cancer
fig, ax = plt.subplots(figsize=(7.5, 0.22 * len(S) + 1.2))
y = np.arange(len(S))
for s, col, mk in ((0, "#7B2D26", "v"), (1, "#D55E00", "<"), (3, "#56B4E9", ">"), (4, "#0072B2", "^")):
    ax.scatter(S[f"logOR_{STATES[s]}"], y, color=col, marker=mk, s=18, label=STATES[s], zorder=3)
ax.axvline(0, color="k", lw=0.6); ax.set_yticks(y); ax.set_yticklabels(S.cancer); ax.invert_yaxis()
ax.set_xlabel("log odds ratio of a missing value vs copy-neutral regions (median tumor)")
ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out, f"pancancer_fig1_mechanism.{ext}"), dpi=300 if ext == "png" else None)
plt.close(fig)

# Figure 2: imputation error, proposed vs k-nearest tumors
fig, ax = plt.subplots(figsize=(4.2, 4))
ax.scatter(S.mae_knn, S.mae_proposed, s=14, color="#0072B2")
for _, q in S.iterrows():
    ax.annotate(q.cancer, (q.mae_knn, q.mae_proposed), fontsize=5, xytext=(2, 1), textcoords="offset points")
lim = [0, max(S.mae_knn.max(), S.mae_proposed.max()) * 1.1]
ax.plot(lim, lim, "k:", lw=0.7); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("MAE, k-nearest tumors"); ax.set_ylabel("MAE, raw-signal imputation")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out, f"pancancer_fig2_imputation.{ext}"), dpi=300 if ext == "png" else None)
plt.close(fig)

# Figure 3: tumor-suppressor loci, missing share with vs without loss
if len(L):
    fig, ax = plt.subplots(1, len(LOCI), figsize=(9, 3), sharey=True)
    for k, g in enumerate(LOCI):
        q = L[(L.locus == g) & (L.tumors_loss >= 5)]
        ax[k].scatter(100 * q.miss_other, 100 * q.miss_loss, s=10, color="#D55E00")
        for _, w in q.iterrows():
            ax[k].annotate(w.cancer, (100 * w.miss_other, 100 * w.miss_loss), fontsize=5, xytext=(2, 1), textcoords="offset points")
        m = max(1.0, 100 * max(q.miss_loss.max() if len(q) else 1, q.miss_other.max() if len(q) else 1)) * 1.1
        ax[k].plot([0, m], [0, m], "k:", lw=0.7); ax[k].set_title(g, fontsize=9)
        ax[k].set_xlabel("% missing, no loss")
    ax[0].set_ylabel("% missing, loss at locus")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"pancancer_fig3_loci.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)

num = [f"cancers {len(S)}, tumors {int(S.tumors.sum())}",
       f"loss log OR > 0 in {int((S.logOR_loss > 0).sum())} of {S.logOR_loss.notna().sum()} cancers; median {S.logOR_loss.median():+.2f} "
       f"(range {S.logOR_loss.min():+.2f} to {S.logOR_loss.max():+.2f})",
       f"gain log OR < 0 in {int((S.logOR_gain < 0).sum())} of {S.logOR_gain.notna().sum()}; median {S.logOR_gain.median():+.2f}",
       f"amplification log OR < 0 in {int((S['logOR_amplification'] < 0).sum())} of {S['logOR_amplification'].notna().sum()}; "
       f"median {S['logOR_amplification'].median():+.2f}",
       f"deep loss log OR median {S['logOR_deep loss'].median():+.2f} over {S['logOR_deep loss'].notna().sum()} cancers",
       f"monotone (deep loss > loss > neutral > gain > amplification medians) in "
       f"{int(((S['miss_deep loss'] > S.miss_loss) & (S.miss_loss > S.miss_neutral) & (S.miss_neutral > S.miss_gain) & (S.miss_gain > S.miss_amplification)).sum())} of {len(S)}",
       f"SNP6 lowest-5% vs highest-5% missing ratio: median {S.snp6_ratio.median():.1f} (range {S.snp6_ratio.min():.1f}-{S.snp6_ratio.max():.1f})",
       f"imputation: proposed beats kNN in {int((S.mae_proposed < S.mae_knn).sum())} of {len(S)}; median reduction "
       f"{100 * S.mae_reduction_vs_knn.median():.0f}% (range {100 * S.mae_reduction_vs_knn.min():.0f}-{100 * S.mae_reduction_vs_knn.max():.0f}%)",
       f"copy-number term changes MAE by at most {np.abs(S.mae_proposed - S.mae_no_cn).max():.4f}",
       f"genome-wide loss-minus-neutral contrast change: median over cancers {S.contrast_change_median.median():+.4f}, "
       f"max {S.contrast_change_median.abs().max():.4f}"]
for g in LOCI:
    q = L[(L.locus == g) & (L.tumors_loss >= 5)]
    if len(q):
        num.append(f"{g}: cancers with >=5 loss tumors {len(q)}; missing higher with loss in {int((q.miss_loss > q.miss_other).sum())}; "
                   f"median ratio {q.ratio.median():.1f}")
open(os.path.join(out, "numbers.txt"), "w").write("\n".join(num) + "\n")
print("\n".join(num))
print(S.round(4).to_string(index=False))
