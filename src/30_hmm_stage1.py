#!/usr/bin/env python3
"""
Stage 1 (GPU): hidden-copy-number HMM along the genome with state-dependent (MNAR) probe failure.

For tumor n and probe l (ordered along each autosome), hidden state S_nl in K = 5 copy-number levels
(deep loss, loss, neutral, gain, amplification). Observed per probe:
  z_nl  standardized log2 total IDAT intensity (probe baseline and scale removed across tumors,
        tumor median removed)                       z | S = k   ~ Normal(mu_nk, sigma_n^2)
  r_nl  1 if the GDC beta value is missing          r | S = k   ~ Bernoulli(pi_nk)   <- MNAR mechanism
Transitions depend on the genomic distance d to the previous probe:
  P(S_l = j | S_{l-1} = i) = e 1[i = j] + (1 - e) rho_nj,   e = exp(-d / L)
Parameters per tumor (mu_nk, sigma_n, pi_nk, rho_nk) by EM; states are re-sorted by mu after each M-step.
Forward-backward is run on the GPU for all tumors and all 22 chromosomes at once (chromosomes padded).

Outputs (in the project's arrays/ folder): hmm1_state.npy (MAP state, int8), hmm1_ploss.npy
(posterior P(loss or deep loss), float16); results/hmm1_<PROJECT>.txt with
  - missing rate by hidden state (the MNAR mechanism), log odds ratio vs neutral
  - validation against SNP6 copy number (never used in fitting)
  - ablation: the same model without the missingness emission (--no-miss)
Usage: 30_hmm_stage1.py DATA_DIR PROJECT [--iters 40] [--L 3e6] [--no-miss] [--selftest]
"""
import argparse, os, time
import numpy as np, pandas as pd, torch

ap = argparse.ArgumentParser()
ap.add_argument("ddir", nargs="?"); ap.add_argument("proj", nargs="?")
ap.add_argument("--iters", type=int, default=40); ap.add_argument("--L", type=float, default=3e6)
ap.add_argument("--no-miss", action="store_true"); ap.add_argument("--miss-only", action="store_true"); ap.add_argument("--selftest", action="store_true")
ap.add_argument("--tumor-chunk", type=int, default=0, help="0 = all tumors at once")
a = ap.parse_args()
torch.manual_seed(100); np.random.seed(100)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K = 5; NEUTRAL = 2
NAMES = ["deep loss", "loss", "neutral", "gain", "amplification"]


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


# ----------------------------------------------------------------------------- data
def load_real():
    d = os.path.join(a.ddir, a.proj, "arrays")
    S = pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t"); keep = S.ok.values.astype(bool)
    pr = pd.read_csv(os.path.join(d, "probes.tsv.gz"), sep="\t")
    beta = np.load(os.path.join(d, "beta.npy"), mmap_mode="r")[keep]
    logI = np.asarray(np.load(os.path.join(d, "logI.npy"), mmap_mode="r")[keep], np.float32)
    cn = np.asarray(np.load(os.path.join(d, "cn.npy"), mmap_mode="r")[keep], np.float32)
    r = np.isnan(beta).astype(np.float32)
    ok_p = np.isfinite(logI).all(0) & (r.mean(0) < 0.5)            # drop probes missing in >= 50% (systematic)
    say(f"{a.proj}: {keep.sum()} tumors, {ok_p.sum()} / {len(pr)} probes used")
    logI, r, cn, pr = logI[:, ok_p], r[:, ok_p], cn[:, ok_p], pr[ok_p].reset_index(drop=True)
    med = np.median(logI, 0); mad = np.median(np.abs(logI - med), 0) * 1.4826
    z = (logI - med) / np.maximum(mad, 1e-3)
    z -= np.median(z, 1, keepdims=True)
    return z.astype(np.float32), r, cn, pr.chrn.values, pr.pos.values, d, ok_p


def simulate(N=24, per_chr=1500, seed=100):
    rng = np.random.default_rng(seed)
    chrn = np.repeat(np.arange(1, 23), per_chr)
    pos = np.concatenate([np.sort(rng.choice(int(2.4e8), per_chr, replace=False)) for _ in range(22)])
    mu = np.array([-2.2, -1.0, 0.0, 0.8, 1.8]); pim = np.array([0.15, 0.03, 0.008, 0.004, 0.002])
    S = np.full((N, len(pos)), NEUTRAL)
    for n in range(N):
        for _ in range(12):                                          # 12 aberrant segments per tumor
            c = rng.integers(1, 23); ix = np.where(chrn == c)[0]
            s0 = rng.integers(0, len(ix) - 200); ln = rng.integers(50, 600)
            S[n, ix[s0:s0 + ln]] = rng.choice([0, 1, 1, 3, 3, 4])
    z = mu[S] + rng.normal(0, 0.6, S.shape)
    r = (rng.uniform(size=S.shape) < pim[S]).astype(np.float32)
    return z.astype(np.float32), r, S, chrn, pos, pim


# ----------------------------------------------------------------------------- model
def pack(z, r, chrn, pos, L):
    """-> tensors [Lmax, C*N] (chromosome-major batch) and decay e [Lmax, C] (1 on padding)."""
    N = z.shape[0]; chrs = np.unique(chrn); C = len(chrs)
    idx = [np.where(chrn == c)[0] for c in chrs]; Lmax = max(len(i) for i in idx)
    Z = np.zeros((Lmax, C, N), np.float32); R = np.zeros_like(Z); M = np.zeros((Lmax, C), np.float32)
    E = np.ones((Lmax, C), np.float32)
    for ci, ix in enumerate(idx):
        n = len(ix)
        Z[:n, ci] = z[:, ix].T; R[:n, ci] = r[:, ix].T; M[:n, ci] = 1
        d = np.diff(pos[ix], prepend=pos[ix][0]).astype(np.float64)
        e = np.exp(-d / L); e[0] = 0.0; E[:n, ci] = e
    t = lambda x: torch.from_numpy(x).to(dev)
    return t(Z.reshape(Lmax, C * N)), t(R.reshape(Lmax, C * N)), t(M), t(E), idx, C


def fit(z, r, chrn, pos, use_miss=True, iters=40, L=3e6):
    N = z.shape[0]
    Z, R, Mk, E, idx, C = pack(z, r, chrn, pos, L)
    Lmax, B = Z.shape
    tum = torch.arange(B, device=dev) % N                              # batch -> tumor
    valid = Mk.repeat_interleave(N, dim=1)                             # [Lmax, B]
    # init per tumor
    q = np.quantile(z, [0.5], axis=1)[0]; s = np.median(np.abs(z - q[:, None]), 1) * 1.4826
    mu = torch.tensor(q[:, None] + np.array([-2.5, -1.0, 0.0, 1.0, 2.5])[None] * s[:, None], device=dev)
    sig = torch.tensor(s, device=dev).clamp_min(0.05)
    rm = float(r.mean())
    pim = torch.full((N, K), rm, device=dev, dtype=torch.float64)
    rho = torch.tensor([0.02, 0.1, 0.76, 0.1, 0.02], device=dev, dtype=torch.float64).repeat(N, 1)
    mu = mu.double(); sig = sig.double()
    CH = 2048
    G = torch.empty((Lmax, B, K), device=dev, dtype=torch.float32)  # emissions, then posteriors
    A = torch.empty_like(G)
    e = E.repeat_interleave(N, dim=1)                                   # [Lmax, B]
    hist = []
    for it in range(iters):
        t0 = time.time()
        m_, s_, p_, rh = mu[tum].float(), sig[tum].float(), pim[tum].float().clamp(1e-6, 1 - 1e-6), rho[tum].float()
        lp, l1p, ls = torch.log(p_), torch.log1p(-p_), torch.log(s_)[:, None]
        ll = 0.0
        for c0 in range(0, Lmax, CH):                                   # emissions in position chunks
            sl = slice(c0, min(Lmax, c0 + CH))
            lb = -0.5 * ((Z[sl, :, None] - m_) / s_[:, None]) ** 2 - ls
            if use_miss:
                lb = lb + R[sl, :, None] * lp + (1 - R[sl, :, None]) * l1p
            lb = lb * valid[sl, :, None]
            mx = lb.max(-1, keepdim=True).values
            G[sl] = torch.exp(lb - mx)                                  # scaled emissions b
            ll += mx.squeeze(-1).mul(valid[sl]).sum().item()
            del lb, mx
        # forward
        prev = rh.clone()
        for l in range(Lmax):
            el = e[l][:, None]
            pr = el * prev + (1 - el) * rh
            al = pr * G[l]
            c = al.sum(-1, keepdim=True)
            al = al / c
            A[l] = al; prev = al
            ll += torch.log(c.squeeze(-1)).mul(valid[l]).sum().item()
        # backward (posteriors written into G)
        bet = torch.ones((B, K), device=dev)
        for l in range(Lmax - 1, -1, -1):
            g = A[l] * bet; g = g / g.sum(-1, keepdim=True)
            bl = G[l] * bet
            if l > 0:
                el = e[l][:, None]
                bet = el * bl + (1 - el) * (bl * rh).sum(-1, keepdim=True)
                bet = bet / bet.sum(-1, keepdim=True)
            G[l] = g
        # M-step (sums over positions and chromosomes, per tumor), accumulated in position chunks
        s0 = torch.zeros((B, K), device=dev, dtype=torch.float64); s1 = torch.zeros_like(s0)
        s2 = torch.zeros_like(s0); sr = torch.zeros_like(s0)
        for c0 in range(0, Lmax, CH):
            sl = slice(c0, min(Lmax, c0 + CH))
            Wc = G[sl] * valid[sl, :, None]; zc = Z[sl, :, None]
            s0 += Wc.sum(0).double(); s1 += (Wc * zc).sum(0).double(); s2 += (Wc * zc * zc).sum(0).double()
            sr += (Wc * R[sl, :, None]).sum(0).double()
        pt = lambda x: x.view(C, N, K).sum(0)
        w = pt(s0) + 1e-9; S1 = pt(s1); S2 = pt(s2)
        mu = S1 / w
        sig = torch.sqrt((S2 - 2 * mu * S1 + mu * mu * w).sum(1) / w.sum(1)).clamp_min(0.05)
        pim = (pt(sr) + rm) / (w + 1.0)
        rho = w / w.sum(1, keepdim=True)
        o = torch.argsort(mu, 1)                                        # keep states ordered by intensity
        mu, pim, rho = mu.gather(1, o), pim.gather(1, o), rho.gather(1, o)
        if not torch.equal(o, torch.arange(K, device=dev).expand_as(o)):
            G.copy_(torch.gather(G, 2, o[tum].unsqueeze(0).expand(Lmax, -1, -1)))
        hist.append(ll)
        say(f"  iter {it + 1:2d}  loglik {ll:,.1f}  ({time.time() - t0:.1f}s)")
        if it > 3 and abs(hist[-1] - hist[-2]) < 1e-6 * abs(hist[-1]):
            break
    # unpack posteriors to [N, P]
    P = z.shape[1]; post = np.zeros((N, P, K), np.float32)
    Gc = G.view(Lmax, C, N, K)
    for ci, ix in enumerate(idx):
        post[:, ix] = Gc[:len(ix), ci].permute(1, 0, 2).cpu().numpy()
    return post, mu.cpu().numpy(), sig.cpu().numpy(), pim.cpu().numpy(), rho.cpu().numpy(), hist


def fit_chunked(z, r, chrn, pos, use_miss, iters, L, tc):
    """Parameters are per tumor, so fitting tumor groups separately is exact; it bounds GPU memory.
    Returns MAP state [N,P] int8, P(loss) [N,P] float16, posterior intensity shift [N,P] float16,
    per-tumor expected probes and missing counts by state [N,K], parameters, and log-likelihood traces."""
    N, P = z.shape
    mapk = np.zeros((N, P), np.int8); ploss = np.zeros((N, P), np.float16); shift = np.zeros((N, P), np.float16)
    occ = np.zeros((N, K)); mis = np.zeros((N, K)); pars = []; hists = []
    for g0 in range(0, N, tc):
        g = slice(g0, min(N, g0 + tc))
        say(f" tumors {g.start + 1}-{g.stop} of {N}")
        post, mu, sig, pim, rho, hist = fit(z[g], r[g], chrn, pos, use_miss, iters, L)
        mapk[g] = post.argmax(-1); ploss[g] = post[..., :2].sum(-1); shift[g] = (post * mu[:, None, :]).sum(-1)
        occ[g] = post.sum(1); mis[g] = (post * r[g][..., None]).sum(1)
        pars.append((mu, sig, pim, rho)); hists.append(hist)
        del post
    return mapk, ploss, shift, occ, mis, pars, hists


def mnar_table(occ, mis):
    rows = []
    for k in range(K):
        m = mis[:, k] / np.maximum(occ[:, k], 1e-9); o = occ[:, k]
        rows.append((NAMES[k], np.median(o), np.median(m[o > 200]) if (o > 200).any() else np.nan, int((o > 200).sum())))
    t = pd.DataFrame(rows, columns=["state", "median probes/tumor", "median missing rate", "tumors (>200 probes)"])
    ref = t.loc[NEUTRAL, "median missing rate"]
    t["log OR vs neutral"] = np.log((t["median missing rate"] / (1 - t["median missing rate"]))
                                    / (ref / (1 - ref)))
    return t


def _old_mnar_table(post, r):
    rows = []
    for k in range(K):
        w = post[..., k]; m = (w * r).sum(1) / np.maximum(w.sum(1), 1e-9); occ = w.sum(1)
        rows.append((NAMES[k], np.median(occ), np.median(m[occ > 200]) if (occ > 200).any() else np.nan,
                     int((occ > 200).sum())))
    t = pd.DataFrame(rows, columns=["state", "median probes/tumor", "median missing rate", "tumors (>200 probes)"])
    ref = t.loc[NEUTRAL, "median missing rate"]
    t["log OR vs neutral"] = np.log((t["median missing rate"] / (1 - t["median missing rate"]))
                                    / (ref / (1 - ref)))
    return t


# ----------------------------------------------------------------------------- run
if a.selftest:
    z, r, S, chrn, pos, pim_true = simulate()
    out = []
    for um in (True, False):
        mapk, ploss, shift, occ, mis, pars, hists = fit_chunked(z, r, chrn, pos, um, a.iters, a.L, a.tumor_chunk or 10)
        acc = (mapk == S).mean(); accl = (mapk[S < 2] == S[S < 2]).mean()
        pim = np.concatenate([p[2] for p in pars])
        out.append(f"use_miss={um}: state accuracy {acc:.3f}, accuracy in loss states {accl:.3f}, "
                   f"missing prob by state (median over tumors) {np.round(np.median(pim, 0), 4)} vs true {pim_true}")
        out.append(mnar_table(occ, mis).round(4).to_string(index=False))
    print("\n".join(out))
    raise SystemExit
z, r, cn, chrn, pos, d, ok_p = load_real()
res_dir = os.path.join(a.ddir, "results"); os.makedirs(res_dir, exist_ok=True)
lines = []
for um in ([False] if a.no_miss else [True] if a.miss_only else [True, False]):
    tag = "with missingness emission (MNAR)" if um else "without missingness emission (ablation)"
    say(f"fitting {tag}")
    t0 = time.time()
    mapk, ploss, shift, occ, mis, pars, hists = fit_chunked(z, r, chrn, pos, um, a.iters, a.L, a.tumor_chunk or 256)
    shift = shift.astype(np.float32)
    # validation against SNP6 copy number (truth never used in fitting)
    ok = np.isfinite(cn)
    tl = cn < -0.3; tg = cn > 0.3; pl = mapk < NEUTRAL; pg = mapk > NEUTRAL
    sens = (pl & tl & ok).sum() / max((tl & ok).sum(), 1); spec = (~pl & ~tl & ok).sum() / max((~tl & ok).sum(), 1)
    sens_g = (pg & tg & ok).sum() / max((tg & ok).sum(), 1)
    cors = [np.corrcoef(shift[n, ok[n]], cn[n, ok[n]])[0, 1] for n in range(len(cn)) if ok[n].sum() > 1000]
    conv = [abs(h[-1] - h[-2]) / abs(h[-1]) if len(h) > 1 else float("nan") for h in hists]
    lines += [f"== {a.proj}: {tag}", f"EM iterations per tumor chunk {[len(h) for h in hists]} (cap {a.iters}); final relative "
              f"log-likelihood change per chunk {[f'{c:.1e}' for c in conv]}; time {time.time() - t0:.0f}s",
              mnar_table(occ, mis).round(4).to_string(index=False),
              f"Validation vs SNP6 copy number: loss sensitivity {sens:.3f}, specificity {spec:.3f}; gain sensitivity "
              f"{sens_g:.3f}; per-tumor correlation of posterior intensity shift with SNP6 log2 ratio: median "
              f"{np.median(cors):.3f} (IQR {np.percentile(cors, 25):.3f}-{np.percentile(cors, 75):.3f})", ""]
    if um:
        P0 = len(ok_p)
        st = np.full((len(cn), P0), -1, np.int8); st[:, ok_p] = mapk
        pl16 = np.full((len(cn), P0), np.nan, np.float16); pl16[:, ok_p] = ploss
        np.save(os.path.join(d, "hmm1_state.npy"), st); np.save(os.path.join(d, "hmm1_ploss.npy"), pl16)
txt = "\n".join(lines); print(txt)
open(os.path.join(res_dir, f"hmm1_{a.proj}{'_converged' if a.iters > 40 else ''}.txt"), "w").write(txt + "\n")
