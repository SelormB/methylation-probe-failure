#!/usr/bin/env python3
"""Pilot check 1: within the same tumor, is a 450K probe more often missing
when it sits in a deleted region?  Uses GDC primary-tumor beta values and
masked copy-number segments (both open access) for one TCGA project.
Usage: 02_mnar_check.py PROJECT N_PATIENTS DATA_DIR OUT_TXT"""
import os, sys, gzip, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from gdc import flt, hits, download

proj = sys.argv[1] if len(sys.argv) > 1 else "TCGA-HNSC"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
ddir = sys.argv[3] if len(sys.argv) > 3 else "data"
out = sys.argv[4] if len(sys.argv) > 4 else "pilot/02_mnar_check.txt"
ref = os.path.join(os.path.dirname(__file__), "..", "ref", "hm450_hg38_probes.tsv.gz")
os.makedirs(ddir, exist_ok=True)
rng = np.random.default_rng(100)
log = open(out, "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---- 1. find patients with both files -------------------------------------
P = ("cases.project.project_id", [proj]); T = ("cases.samples.sample_type", ["Primary Tumor"])
fields = ["file_id", "file_name", "cases.submitter_id"]
B = hits("files", flt(P, T, ("data_type", ["Methylation Beta Value"]),
                      ("platform", ["Illumina Human Methylation 450"])), fields)
C = hits("files", flt(P, T, ("data_type", ["Masked Copy Number Segment"])), fields)
bmap, cmap = {}, {}
for x in B: bmap.setdefault(x["cases"][0]["submitter_id"], x)
for x in C: cmap.setdefault(x["cases"][0]["submitter_id"], x)
both = sorted(set(bmap) & set(cmap))
say(f"{proj}: betas {len(bmap)}, CN segments {len(cmap)}, both {len(both)}")
if not both:
    say("No patients with both files; stopping."); sys.exit(0)
pick = list(rng.choice(both, size=min(N, len(both)), replace=False))
say(f"Using {len(pick)} patients (set.seed equivalent: numpy seed 100)")

# ---- 2. download (parallel, resumable) ------------------------------------
jobs = []
for cid in pick:
    for kind, m in (("beta", bmap), ("seg", cmap)):
        f = m[cid]; jobs.append((f["file_id"], os.path.join(ddir, f"{cid}.{kind}.txt")))
ok = set()
with cf.ThreadPoolExecutor(6) as ex:
    fut = {ex.submit(download, fid, dst): dst for fid, dst in jobs}
    for k, f in enumerate(cf.as_completed(fut), 1):
        try:
            f.result(); ok.add(fut[f])
        except Exception as e:
            say("download failed:", fut[f], e)
        if k % 50 == 0: say(f"  downloaded {k}/{len(jobs)}")
pick = [c for c in pick if os.path.join(ddir, f"{c}.beta.txt") in ok and os.path.join(ddir, f"{c}.seg.txt") in ok]
say(f"Patients with both files downloaded: {len(pick)}")

# ---- 3. read ----------------------------------------------------------------
probes = pd.read_csv(ref, sep="\t")
probes = probes[(probes.mask_general == 0) & probes.chr.isin([f"chr{i}" for i in range(1, 23)])]
probes = probes.sort_values(["chr", "pos"]).reset_index(drop=True)
idx = pd.Index(probes.probe)

def read_beta(path):
    b = pd.read_csv(path, sep="\t", header=None, names=["probe", "beta"], comment="#",
                    na_values=["NA", "NaN", ""], dtype={"probe": str})
    b = b[b.probe.str.startswith(("cg", "ch"))]
    v = pd.to_numeric(b.beta, errors="coerce").values
    s = pd.Series(v, index=b.probe.values)
    return s.reindex(idx).isna().values          # True = missing (absent counts as missing)

def read_seg(path):
    s = pd.read_csv(path, sep="\t")
    s.columns = [c.lower() for c in s.columns]
    chrom = s["chromosome"].astype(str).str.replace("chr", "", regex=False)
    s["chr"] = "chr" + chrom
    return s.rename(columns={"segment_mean": "seg"})[["chr", "start", "end", "seg"]]

seg_val = np.full((len(pick), len(probes)), np.nan, dtype=np.float32)
miss = np.zeros((len(pick), len(probes)), dtype=bool)
chr_groups = {c: g.index.values for c, g in probes.groupby("chr")}
for i, cid in enumerate(pick):
    try:
        miss[i] = read_beta(os.path.join(ddir, f"{cid}.beta.txt"))
        sg = read_seg(os.path.join(ddir, f"{cid}.seg.txt"))
        for c, ix in chr_groups.items():
            ss = sg[sg.chr == c].sort_values("start")
            if ss.empty: continue
            pos = probes.pos.values[ix]
            j = np.searchsorted(ss.start.values, pos, side="right") - 1
            okj = (j >= 0) & (pos <= ss.end.values[np.clip(j, 0, None)])
            seg_val[i, ix[okj]] = ss.seg.values[j[okj]]
    except Exception as e:
        say("parse failed:", cid, e); seg_val[i] = np.nan

# drop probes missing in >=50% of tumors (systematic, not sample-specific)
sysmiss = miss.mean(0) >= 0.5
say(f"Probes analysed: {(~sysmiss).sum()} (dropped {sysmiss.sum()} missing in >=50% of tumors)")
miss, seg_val = miss[:, ~sysmiss], seg_val[:, ~sysmiss]
say(f"Overall missing rate (sample-specific probes): {miss.mean():.4%}")

# ---- 4. missing rate by copy-number state, within tumor ---------------------
bins = [("deep deletion (<-1.0)", -np.inf, -1.0), ("deletion (-1.0,-0.3)", -1.0, -0.3),
        ("neutral (-0.1,0.1)", -0.1, 0.1), ("gain (0.3,1.0)", 0.3, 1.0), ("amplification (>1.0)", 1.0, np.inf)]
rate = {}
for name, lo, hi in bins:
    m = (seg_val > lo) & (seg_val <= hi)
    n = m.sum(1); r = np.where(n >= 200, (miss & m).sum(1) / np.maximum(n, 1), np.nan)
    rate[name] = r
    if not np.isfinite(r).any():
        say(f"  {name:<24} tumors=   0  (too few probes in this state)"); continue
    say(f"  {name:<24} tumors={np.isfinite(r).sum():>4}  probes/tumor={np.median(n):>8.0f}  "
        f"missing rate median={np.nanmedian(r):.4%} mean={np.nanmean(r):.4%}")

def paired(a, b, label):
    k = np.isfinite(a) & np.isfinite(b)
    if k.sum() < 10:
        say(f"  {label}: too few tumors ({k.sum()})"); return
    d = a[k] - b[k]
    boot = [rng.choice(d, d.size).mean() for _ in range(2000)]
    ratio = np.nanmean(a[k]) / max(np.nanmean(b[k]), 1e-12)
    say(f"  {label}: n={k.sum()}, tumors with higher missingness in first group = {(d>0).mean():.1%}, "
        f"mean diff = {d.mean():.4%} (95% CI {np.percentile(boot,2.5):.4%}, {np.percentile(boot,97.5):.4%}), "
        f"rate ratio = {ratio:.2f}")
say("\nPaired within-tumor comparisons:")
paired(rate["deep deletion (<-1.0)"], rate["neutral (-0.1,0.1)"], "deep deletion vs neutral")
paired(rate["deletion (-1.0,-0.3)"], rate["neutral (-0.1,0.1)"], "deletion vs neutral")
paired(rate["gain (0.3,1.0)"], rate["neutral (-0.1,0.1)"], "gain vs neutral (control)")

# pooled dose-response: missing rate by copy-number decile
v = seg_val.ravel(); mm = miss.ravel(); k = np.isfinite(v)
q = np.unique(np.quantile(v[k], np.linspace(0, 1, 11)))
say("\nPooled missing rate by copy-number (segment mean) decile:")
for a, b in zip(q[:-1], q[1:]):
    s = k & (v >= a) & (v <= b)
    say(f"  [{a:+.2f}, {b:+.2f}]  probes={s.sum():>10}  missing={mm[s].mean():.4%}")
say("\nRead: a clear rise in missingness with deletion (and no rise with gain) supports the MNAR premise.")
log.close()
