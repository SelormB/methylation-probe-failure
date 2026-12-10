#!/usr/bin/env python3
"""Build analysis arrays for one project from the downloaded files.

For every tumor and every autosomal, non-masked 450K probe (Zhou et al. 2017 hg38 manifest):
  beta    GDC SeSAMe beta value; NaN = missing (failed detection or masked)       -> the data with MNAR holes
  logI    log2(M + U + 1) from the raw IDAT intensities (always observed)         -> signal, tracks copy number
  braw    M / (M + U + 100) from the IDATs (noisy, but available where beta is missing) -> validation only
  cn      SNP6 masked copy-number segment mean (log2 ratio) at the probe          -> validation truth only
Arrays are written as .npy memmaps (float16) so memory stays small.
Parser check: correlation of braw with beta on observed probes must exceed 0.9 for the first tumors,
otherwise the IDAT reader is wrong and the script stops.
Usage: 11_build.py DATA_DIR PROJECT REF_PROBES
"""
import os, sys, json, gzip, struct
import numpy as np, pandas as pd

ddir, proj, ref = sys.argv[1], sys.argv[2], sys.argv[3]
base = os.path.join(ddir, proj); fdir = os.path.join(base, "files")
rows = json.load(open(os.path.join(base, "manifest.json")))
N = len(rows)


def read_idat(path):
    """Minimal reader for unencrypted Illumina IDAT v3 (as illuminaio::readIDAT_nonenc)."""
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if raw[:4] != b"IDAT":
        raise ValueError(f"not an IDAT file: {path}")
    version = struct.unpack_from("<q", raw, 4)[0]
    if version != 3:
        raise ValueError(f"IDAT version {version} not supported (encrypted?)")
    nf = struct.unpack_from("<i", raw, 12)[0]
    off = {}
    for i in range(nf):
        code, o = struct.unpack_from("<Hq", raw, 16 + 10 * i)
        off[code] = o
    n = struct.unpack_from("<i", raw, off[1000])[0]
    ids = np.frombuffer(raw, "<i4", n, off[102])
    mean = np.frombuffer(raw, "<u2", n, off[104]).astype(np.float32)
    return pd.Series(mean, index=ids)


pr = pd.read_csv(ref, sep="\t")
pr = pr[(pr.mask_general == 0) & pr.chr.isin([f"chr{i}" for i in range(1, 23)])].copy()
pr["chrn"] = pr.chr.str[3:].astype(int)
pr = pr.sort_values(["chrn", "pos"]).reset_index(drop=True)
P = len(pr)
t1 = pr.address_B.notna().values
aA = pr.address_A.values.astype(np.int64); aB = pr.address_B.fillna(0).values.astype(np.int64)
red1 = t1 & (pr.channel.values == "R")
print(f"{proj}: {N} tumors x {P} probes (type I {t1.sum()}, type II {(~t1).sum()})", flush=True)

outd = os.path.join(base, "arrays"); os.makedirs(outd, exist_ok=True)
mm = {k: np.lib.format.open_memmap(os.path.join(outd, f"{k}.npy"), "w+", np.float16, (N, P))
      for k in ("beta", "logI", "braw", "cn")}
pidx = pd.Index(pr.probe)
chroms = {c: g.index.values for c, g in pr.groupby("chr")}
good = np.ones(N, bool)
for i, r in enumerate(rows):
    c = r["case"]
    try:
        b = pd.read_csv(os.path.join(fdir, f"{c}.beta.txt"), sep="\t", header=None, names=["p", "b"],
                        na_values=["NA", "NaN", ""], dtype={"p": str}, comment="#")
        b = pd.Series(pd.to_numeric(b.b, errors="coerce").values, index=b.p.values)
        beta = b.reindex(pidx).values.astype(np.float32)
        G = read_idat(os.path.join(fdir, f"{c}.grn.idat")); R = read_idat(os.path.join(fdir, f"{c}.red.idat"))
        gA = G.reindex(aA).values; gB = G.reindex(aB).values; rA = R.reindex(aA).values; rB = R.reindex(aB).values
        U = np.where(t1, np.where(red1, rA, gA), rA)                 # type II: U = red, M = green
        M = np.where(t1, np.where(red1, rB, gB), gA)
        logI = np.log2(M + U + 1.0); braw = M / (M + U + 100.0)
        s = pd.read_csv(os.path.join(fdir, f"{c}.seg.txt"), sep="\t"); s.columns = [x.lower() for x in s.columns]
        s["chr"] = "chr" + s.chromosome.astype(str).str.replace("chr", "", regex=False)
        cn = np.full(P, np.nan, np.float32)
        for ch, ix in chroms.items():
            ss = s[s.chr == ch].sort_values("start")
            if ss.empty:
                continue
            pos = pr.pos.values[ix]; j = np.searchsorted(ss.start.values, pos, side="right") - 1
            ok = (j >= 0) & (pos <= ss.end.values[np.clip(j, 0, None)])
            cn[ix[ok]] = ss.segment_mean.values[j[ok]]
        if i < 5:
            o = np.isfinite(beta) & np.isfinite(braw)
            rho = np.corrcoef(beta[o], braw[o])[0, 1]
            print(f"  parser check {c}: corr(IDAT beta, GDC beta) = {rho:.3f}, missing beta {np.isnan(beta).mean():.2%}",
                  flush=True)
            if rho < 0.9:
                raise SystemExit("IDAT parser check failed (correlation < 0.9); stopping")
        mm["beta"][i] = beta; mm["logI"][i] = logI; mm["braw"][i] = braw; mm["cn"][i] = cn
    except SystemExit:
        raise
    except Exception as e:
        good[i] = False; print("  skipped", c, e, flush=True)
    if (i + 1) % 50 == 0:
        print(f"  built {i + 1}/{N}", flush=True)
for v in mm.values():
    v.flush()
pr[["probe", "chr", "chrn", "pos", "address_A", "address_B", "channel"]].to_csv(
    os.path.join(outd, "probes.tsv.gz"), sep="\t", index=False)
pd.DataFrame(rows).assign(ok=good).to_csv(os.path.join(outd, "samples.tsv"), sep="\t", index=False)
print(f"{proj}: arrays written to {outd}; usable tumors {good.sum()}/{N}", flush=True)
