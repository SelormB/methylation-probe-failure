# Data

The raw data (about 225 GB of downloads; about 50 GB after processing into arrays) are too large for GitHub. All files are open access at the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/), and this folder lists exactly which files were used.

| File | What it is |
| --- | --- |
| `gdc_manifest.csv` | One row per tumor (8,300 rows, 32 TCGA projects): project, case, aliquot, and the GDC file IDs and direct download URLs for the SeSAMe beta values, the green and red IDATs, and the SNP6 masked copy-number segments. |
| `gdc_client_manifest.txt` | The same 33,200 file IDs in the format of the official [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool). |

The analysis used 8,290 tumors in 31 cancers. The 10 TCGA-OV rows are listed but were not analysed (fewer than 30 tumors); TCGA-LAML had none.

**Re-download:**

```
python3 scripts/download_gdc.py            # all analysed cancers
python3 scripts/download_gdc.py TCGA-HNSC  # one project
gdc-client download -m data/gdc_client_manifest.txt   # or with the GDC tool
```

Any file can also be fetched directly: `https://api.gdc.cancer.gov/data/<file_id>`.

The probe manifest (hg38 positions, masks, addresses) is in `ref/hm450_hg38_probes.tsv.gz`, from Zhou et al. (2017).
