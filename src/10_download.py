#!/usr/bin/env python3
"""Download open-access TCGA primary-tumor data for one or more projects (resumable).

Per tumor aliquot (sample type 01, Primary Tumor) with all three 450K files:
  Methylation Beta Value (SeSAMe level 3), Masked Intensities Grn + Red (IDAT)
plus the case's Masked Copy Number Segment file (SNP6 array, used only as validation truth),
and case-level clinical data (JSON) for the later survival / target-trial work.
Usage: 10_download.py OUTDIR TCGA-HNSC [TCGA-LUSC ...]
"""
import os, sys, json, concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pilot"))
from gdc import flt, hits, download

out = sys.argv[1]; projects = sys.argv[2:] or ["TCGA-HNSC"]
P450 = "Illumina Human Methylation 450"
F = ["file_id", "file_name", "data_type", "cases.submitter_id", "associated_entities.entity_submitter_id"]


def aliquot(x):
    e = x.get("associated_entities") or [{}]
    return e[0].get("entity_submitter_id", "")


for proj in projects:
    d = os.path.join(out, proj); os.makedirs(os.path.join(d, "files"), exist_ok=True)
    P = ("cases.project.project_id", [proj])
    meth = hits("files", flt(P, ("platform", [P450]),
                             ("data_type", ["Methylation Beta Value", "Masked Intensities"])), F)
    cn = hits("files", flt(P, ("data_type", ["Masked Copy Number Segment"]),
                           ("cases.samples.sample_type", ["Primary Tumor"])), F)
    by = {}
    for x in meth:
        a = aliquot(x)
        if len(a) < 15 or a[13:15] != "01":
            continue
        kind = ("beta" if x["data_type"] == "Methylation Beta Value"
                else "grn" if x["file_name"].endswith(("Grn.idat", "Grn.idat.gz")) else "red")
        by.setdefault(a, {})[kind] = x
    cnby = {}
    for x in cn:
        a = aliquot(x)
        if len(a) >= 15 and a[13:15] == "01":
            cnby.setdefault(x["cases"][0]["submitter_id"], x)
    rows = []
    for a, v in sorted(by.items()):
        case = a[:12]
        if {"beta", "grn", "red"} <= set(v) and case in cnby:
            if any(r["case"] == case for r in rows):
                continue                                         # one aliquot per patient
            rows.append(dict(case=case, aliquot=a, beta=v["beta"]["file_id"], grn=v["grn"]["file_id"],
                             red=v["red"]["file_id"], seg=cnby[case]["file_id"]))
    print(f"{proj}: {len(rows)} primary tumors with beta + both IDATs + copy number", flush=True)
    jobs = [(r[k], os.path.join(d, "files", f"{r['case']}.{k}" + (".idat" if k in ("grn", "red") else ".txt")))
            for r in rows for k in ("beta", "grn", "red", "seg")]
    bad = []
    with cf.ThreadPoolExecutor(8) as ex:
        fut = {ex.submit(download, fid, dst): dst for fid, dst in jobs}
        for i, f in enumerate(cf.as_completed(fut), 1):
            try:
                f.result()
            except Exception as e:
                bad.append(fut[f]); print("FAILED", fut[f], e, flush=True)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} files", flush=True)
    ok = [r for r in rows if not any(p.startswith(os.path.join(d, "files", r["case"] + ".")) for p in bad)]
    json.dump(ok, open(os.path.join(d, "manifest.json"), "w"), indent=0)
    cases = hits("cases", flt(("project.project_id", [proj])),
                 ["submitter_id", "demographic.vital_status", "demographic.days_to_death",
                  "demographic.age_at_index", "demographic.gender",
                  "diagnoses.days_to_last_follow_up", "diagnoses.ajcc_pathologic_stage",
                  "diagnoses.primary_diagnosis", "diagnoses.site_of_resection_or_biopsy",
                  "diagnoses.treatments.treatment_type", "diagnoses.treatments.treatment_or_therapy",
                  "diagnoses.treatments.therapeutic_agents", "diagnoses.treatments.days_to_treatment_start",
                  "exposures.tobacco_smoking_status", "exposures.pack_years_smoked"])
    json.dump(cases, open(os.path.join(d, "clinical_gdc.json"), "w"))
    print(f"{proj}: complete tumors {len(ok)}, failed files {len(bad)}, clinical cases {len(cases)}", flush=True)
