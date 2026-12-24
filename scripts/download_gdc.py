#!/usr/bin/env python3
"""Re-download the raw TCGA files used in this study from the NCI GDC (open access, no login).

Usage:
  python3 scripts/download_gdc.py                 # all 31 analysed cancers
  python3 scripts/download_gdc.py TCGA-HNSC       # one or more projects
Files go to data/raw/<project>/<case>.{beta.txt,grn.idat,red.idat,seg.txt}.
Alternative: gdc-client download -m data/gdc_client_manifest.txt
"""
import csv, os, sys, time, urllib.request, concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, "..", "data", "gdc_manifest.csv")
OUT = os.path.join(HERE, "..", "data", "raw")
KINDS = [("beta_url", "beta.txt"), ("idat_green_url", "grn.idat"),
         ("idat_red_url", "red.idat"), ("snp6_seg_url", "seg.txt")]

def get(url, path, tries=6):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(path + ".part", "wb") as f:
                f.write(r.read())
            os.replace(path + ".part", path)
            return
        except Exception as e:
            time.sleep(2 ** t)
    print("FAILED", url, file=sys.stderr)

def main():
    want = set(sys.argv[1:])
    jobs = []
    for r in csv.DictReader(open(MAN)):
        if want and r["project"] not in want:
            continue
        if not want and r["project"] == "TCGA-OV":   # skipped in the analysis (<30 tumors)
            continue
        d = os.path.join(OUT, r["project"])
        os.makedirs(d, exist_ok=True)
        for col, ext in KINDS:
            jobs.append((r[col], os.path.join(d, f"{r['case']}.{ext}")))
    print(f"{len(jobs)} files")
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: get(*j), jobs))

if __name__ == "__main__":
    main()
