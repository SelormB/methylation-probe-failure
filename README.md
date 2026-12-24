# Probe Failure on Tumor DNA Methylation Arrays Tracks Copy-Number Loss: Raw-Signal Imputation, and When Not to Impute

**Author:** Selorm Buaka, PhD Student, Applied Statistics and Research Methods, University of Northern Colorado ([ORCID 0009-0005-3991-4859](https://orcid.org/0009-0005-3991-4859))

**Compute:** Purdue Anvil (ACCESS): CPU for download and array building, one NVIDIA A100 for the model, imputation and figures (about 6 GPU-hours) · **Language:** Python 3 (NumPy, pandas, PyTorch) · **Seed:** 100

**Final report:** [`methylation_final_report.pdf`](methylation_final_report.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex))

---

## Contents

1. [Summary](#summary)
2. [Research questions](#research-questions)
3. [Main findings](#main-findings)
4. [Data](#data)
5. [Methods](#methods)
6. [Results](#results)
7. [Recommendation](#recommendation)
8. [Limitations](#limitations)
9. [Reproducing the study](#reproducing-the-study)
10. [Repository layout](#repository-layout)
11. [How to cite](#how-to-cite)
12. [References](#references)

---

## Summary

TCGA's processed Illumina 450K methylation data (SeSAMe beta values from the GDC) contain missing values where a probe's signal could not be told apart from background. SeSAMe's masking was designed to remove artifacts in genomic deletions (Zhou et al., 2018), so missing values should follow tumor copy number. This project measures that relationship in 519 head and neck (HNSC) and 368 lung squamous (LUSC) tumors, tests whether modelling it helps, and asks how missing values should be handled.

- **A GPU hidden Markov model** of copy-number state along the genome, fitted from raw array intensities (IDATs), with probe failure depending on the hidden state. SNP-array copy number is used only for validation.
- **A measurement-error imputation** that shrinks each probe's raw IDAT beta toward its cross-tumor mean, by an amount learned from probe type and intensity.
- **A masked-value validation** that hides observed low-intensity values and scores six methods against them.

**Probe failure follows copy number monotonically in both cancers, up to 11× more missing at CDKN2A in tumors that lost it. But modelling that dependence adds nothing; the raw signal does the work, cutting imputation error 30–40% compared with k-nearest tumors. In deep losses, imputation has no tumor meaning, and failed probes should be treated as structurally missing. All of this replicates in 31 TCGA cancers (8,290 tumors).**

![Probe failure by copy-number state and by SNP-array copy number](figures/fig1_mechanism.png)

---

## Research questions

1. How strongly does probe failure depend on tumor copy number, measured with a model that does not see the SNP-array data?
2. Does modelling that dependence improve copy-number inference from the methylation array?
3. How accurately can missing beta values be recovered, and does the copy-number term help?
4. How much do missing values change downstream methylation estimates, genome-wide and at CDKN2A?

---

## Main findings

1. **Failure tracks copy number, monotonically, in both cancers.** Log odds of a missing value relative to copy-neutral regions: deep loss +3.77 (HNSC) / +2.71 (LUSC), loss +1.07 / +0.86, gain −0.61 / −0.63, amplification −1.94 / −1.87.
2. **The pattern holds without the model.** By SNP6 copy number, the missing rate falls from 2.9% (HNSC) and 3.3% (LUSC) in the most deleted 5% of values to 0.5% and 0.6% in the most gained.
3. **Modelling the dependence does not help copy-number calls.** Loss sensitivity 0.74 with the missingness term, 0.76 without (HNSC); 0.68 either way (LUSC).
4. **Raw-signal imputation wins.** Mean absolute error on hidden low-intensity values: 0.041 (HNSC) and 0.037 (LUSC), against 0.059 and 0.062 for k-nearest tumors, the best standard method (30% and 40% lower). The copy-number term changes nothing.
5. **Genome-wide, the missing values barely matter:** imputing them moves the loss-minus-neutral methylation difference by about 0.002.
6. **Locally, they can.** At CDKN2A, 9.3% (HNSC) and 14.7% (LUSC) of probes are missing in tumors with a loss there, against 0.8% and 1.9% in the others; imputation changes 5 and 15 tumors by more than 0.05.

---

## Data

Raw files are too large for GitHub (about 225 GB) but all are open access. **`data/gdc_manifest.csv` lists every tumor and the exact GDC file IDs and download links used; `python3 scripts/download_gdc.py` re-downloads them.** See [`data/README.md`](data/README.md).

Open access through the NCI Genomic Data Commons (TCGA-HNSC, TCGA-LUSC), primary tumors, one aliquot per patient with all four files:

| File | Use |
|---|---|
| Methylation Beta Value (SeSAMe, 450K) | the data with missing values |
| Masked Intensities (IDAT, green and red) | total intensity and raw beta, available even when the beta is missing |
| Masked Copy Number Segment (Affymetrix SNP6) | validation only |
| GDC clinical (JSON) | downloaded for later work, not used here |

519 HNSC and 368 LUSC tumors (4 of about 3,550 downloads failed). Probes: autosomal CpGs without the general quality mask of Zhou et al. (2017), whose hg38 manifest supplies positions, addresses and channels (`ref/hm450_hg38_probes.tsv.gz`). Probes missing in at least half of tumors were dropped (fixed masking), leaving 408,959 (HNSC) and 408,055 (LUSC) probes, with 0.99% and 1.46% of values missing. The IDAT reader was checked against GDC's betas (correlation 0.988–0.997).

---

## Methods

**Copy-number HMM (`src/30_hmm_stage1.py`).** Five hidden states per probe along each autosome (deep loss, loss, neutral, gain, amplification).
- Given the state, standardized total intensity is normal (tumor- and state-specific mean), and the missing indicator is Bernoulli with a state-specific probability. That's the missing-not-at-random mechanism.
- Transitions depend on genomic distance: the state persists with probability exp(−d / 3 Mb).
- Fitted by EM, with forward–backward on one A100 for all tumors and chromosomes at once. All fits converged (relative log-likelihood change < 10⁻⁶ within 65–147 iterations).
- Ablation: the same model without the missingness term.

**Imputation (`src/40_impute_stage2.py`).** On the M-value scale:
- **Prior:** m ~ N(probe mean + shift by probe type and copy-number state, probe variance).
- **Measurement model:** raw IDAT M-value ~ N(a + b·m, s²), fitted separately for each probe type × 20 intensity bins.
- **Imputation:** the posterior mean. At low intensity it leans on the prior; at high intensity, on the raw value.

**Comparators:** probe mean, k-nearest tumors (k = 10), neighbouring CpGs within 1 kb, and the raw IDAT beta used directly.

**Validation:** in every tumor, half of the observed values in the lowest 5% of intensity were hidden (5.3 million in HNSC, 3.7 million in LUSC) and scored against the hidden GDC values.

---

## Results

### Mechanism

| State | HNSC missing | HNSC log OR | LUSC missing | LUSC log OR |
|---|---|---|---|---|
| Deep loss | 17.6% | +3.77 | 7.8% | +2.71 |
| Loss | 1.40% | +1.07 | 1.31% | +0.86 |
| Neutral | 0.49% | 0 | 0.56% | 0 |
| Gain | 0.26% | −0.61 | 0.30% | −0.63 |
| Amplification | 0.07% | −1.94 | 0.09% | −1.87 |

Medians over tumors (`results/hmm1_*_converged.txt`). Deep losses are rare (about 30 probes per tumor, in 106 HNSC and 95 LUSC tumors).

### Copy-number calls vs SNP6

| | HNSC with / without missingness | LUSC with / without |
|---|---|---|
| Loss sensitivity | 0.74 / 0.76 | 0.68 / 0.68 |
| Specificity | 0.86 / 0.85 | 0.84 / 0.84 |
| Gain sensitivity | 0.89 / 0.88 | 0.84 / 0.84 |
| Median correlation with SNP6 | 0.58 / 0.58 | 0.59 / 0.60 |

### Imputation

![Masked-value validation](figures/fig2_imputation.png)

| Method | HNSC MAE | HNSC bias | LUSC MAE | LUSC bias |
|---|---|---|---|---|
| Probe mean | 0.069 | +0.019 | 0.071 | +0.022 |
| k-nearest tumors | 0.059 | +0.019 | 0.062 | +0.021 |
| Neighbouring CpGs | 0.110 | −0.010 | 0.108 | −0.006 |
| Raw IDAT beta | 0.077 | −0.040 | 0.072 | −0.029 |
| Proposed, no copy number | **0.041** | +0.017 | **0.037** | +0.016 |
| Proposed | **0.041** | +0.017 | **0.037** | +0.016 |

(`results/impute2_*_validation.csv`)

### CDKN2A

![CDKN2A missingness and imputation](figures/fig3_cdkn2a.png)

| | HNSC | LUSC |
|---|---|---|
| Tumors with a loss at CDKN2A | 153 of 519 | 94 of 368 |
| CDKN2A probes missing: loss / no loss | 9.3% / 0.8% (11.3×) | 14.7% / 1.9% (7.7×) |
| Mean CDKN2A beta in loss tumors: complete case → imputed | 0.163 → 0.170 | 0.170 → 0.190 |
| Tumors changed by more than 0.05 | 5 | 15 |

---

## Recommendation

- **Outside deep losses,** failed probes are low-quality measurements of DNA that is present. Raw-signal imputation recovers them better than k-nearest tumors or probe means.
- **In deep losses,** the tumor's methylation at the deleted locus is not defined: the signal comes from normal cells and background, which is what the masking removes. **Treat these values as structurally missing; do not impute them,** from other tumors or from the raw signal.
- **Report missingness by copy-number state** when analysing tumor methylation near deletions (for example 9p21).

---

## Pan-cancer replication (31 cancers, 8,290 tumors)

The same pipeline on every TCGA project with 450K data and at least 30 complete tumors (`slurm/60_pancancer_array.sh`, `slurm/61_pancancer_summary.sh`):

- Losses raise and gains lower the odds of a missing value in **31 of 31 cancers**; the full deep loss > loss > neutral > gain > amplification order holds in every cancer. Median log odds ratios: deep loss +2.65, loss +0.99 (range +0.47 to +1.40), gain −0.57, amplification −1.64.
- SNP6 check (model-free): most deleted 5% of values missing a median 6.1× as often as the most gained 5% (range 2.0–24.9).
- Raw-signal imputation beats k-nearest tumors in **31 of 31**; median error reduction 41% (range 24–66%). The copy-number term changes error by at most 0.0003.
- CDKN2A missing more often in tumors with a loss there in 29 of 31 cancers (median 7.6×); PTEN 24 of 24, RB1 31 of 31, SMAD4 29 of 31.

Per-cancer table: `results/pancancer/pancancer_summary.csv`; numbers: `figures/pancancer/numbers.txt`; figures: `figures/pancancer/`. LAML (no 450K) and OV (10 tumors, mostly 27K) were skipped.

## Limitations

1. The validation hides values that *passed* detection, so it is optimistic for truly failed probes; their accuracy needs an external truth such as sequencing.
2. All model-based imputations were biased upward by about 0.017; this was not corrected.
3. The copy-number model is modest (median correlation with SNP6 about 0.58), probably because tumor purity varies.
4. One array type (450K); SNP6 copy-number call accuracy checked only in HNSC and LUSC.
5. Downstream effects were small; the value of this work is the measurement and the recommendation.

---

## Reproducing the study

Run on Anvil from `~/methyl_mnar` (paths in the scripts); data go to `$SCRATCH/methyl_mnar/data`.

| Step | Script | Output |
|---|---|---|
| Pilot checks (file access, treatment counts, missingness vs copy number) | `pilot/01_gdc_meta.py`, `pilot/02_mnar_check.py` | `results/pilot/` |
| Download, build arrays, Python environment | `slurm/10_data.sh` (`src/10_download.py`, `src/11_build.py`) | arrays (not in the repo) |
| Copy-number HMM, 40-iteration run | `slurm/30_hmm_gpu.sh` | `results/hmm1_TCGA-*.txt` |
| HMM to convergence, imputation, figures | `slurm/50_finish_gpu.sh` (`src/30_hmm_stage1.py --iters 150`, `src/40_impute_stage2.py`, `src/41_figures.py`) | `results/hmm1_*_converged.txt`, `results/impute2_*`, `figures/` |

`figures/numbers.txt` holds every number quoted in the report, written by the cluster job. `logs/` holds the job logs.

---

## Repository layout

```
pilot/       GDC helpers and pilot checks
src/         download, array building, HMM, imputation, figures
slurm/       Anvil job scripts
ref/         450K probe annotation (hg38) from Zhou et al. (2017)
results/     model and imputation outputs, pilot results
figures/     cluster-generated figures and numbers.txt
logs/        job logs
paper/       LaTeX source, with code/ for the appendix listing
methylation_final_report.pdf
CITATION.cff
```

---

## How to cite

> Buaka, S. (2026). *Probe Failure on Tumor DNA Methylation Arrays Tracks Copy-Number Loss: Raw-Signal Imputation, and When Not to Impute.* GitHub repository, https://github.com/SelormB/methylation-probe-failure

---

## References

- Bibikova, M., Barnes, B., Tsan, C., et al. (2011). High density DNA methylation array with single CpG site resolution. *Genomics*, 98(4), 288–295.
- Cancer Genome Atlas Network (2015). Comprehensive genomic characterization of head and neck squamous cell carcinomas. *Nature*, 517, 576–582.
- Cancer Genome Atlas Research Network (2012). Comprehensive genomic characterization of squamous cell lung cancers. *Nature*, 489, 519–525.
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society, Series B*, 39(1), 1–38.
- Di Lena, P., Sala, C., Prodi, A., & Nardini, C. (2019). Missing value estimation methods for DNA methylation data. *Bioinformatics*, 35(19), 3786–3793.
- Di Lena, P., Sala, C., Prodi, A., & Nardini, C. (2020). Methylation data imputation performances under different representations and missingness patterns. *BMC Bioinformatics*, 21, 268.
- Du, P., Zhang, X., Huang, C.-C., et al. (2010). Comparison of Beta-value and M-value methods for quantifying methylation levels by microarray analysis. *BMC Bioinformatics*, 11, 587.
- Grossman, R. L., Heath, A. P., Ferretti, V., et al. (2016). Toward a shared vision for cancer genomic data. *New England Journal of Medicine*, 375(12), 1109–1112.
- Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley.
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592.
- Troyanskaya, O., Cantor, M., Sherlock, G., et al. (2001). Missing value estimation methods for DNA microarrays. *Bioinformatics*, 17(6), 520–525.
- Zhou, W., Laird, P. W., & Shen, H. (2017). Comprehensive characterization, annotation and innovative use of Infinium DNA methylation BeadChip probes. *Nucleic Acids Research*, 45(4), e22.
- Zhou, W., Triche, T. J., Laird, P. W., & Shen, H. (2018). SeSAMe: reducing artifactual detection of DNA methylation by Infinium BeadChips in genomic deletions. *Nucleic Acids Research*, 46(20), e123.
