#!/usr/bin/env python3
"""Pilot checks 2 and 3 (API queries only; safe on a login node).
Check 2: which 450K methylation and copy-number files exist, and are they open access?
Check 3: how many patients have treatment records usable for a chemoradiation target trial?
Every section is independent: a failure is reported and the script continues."""
import sys, collections, traceback
sys.path.insert(0, __import__("os").path.dirname(__file__))
from gdc import flt, facets, hits

PROJECTS = sys.argv[1:] or ["TCGA-HNSC", "TCGA-LUSC"]
P450 = "Illumina Human Methylation 450"

def show(title, agg):
    print(f"\n== {title}")
    for field, v in agg.items():
        print(f"  [{field}]")
        for b in v.get("buckets", []):
            print(f"    {str(b['key'])[:60]:<62} {b['doc_count']}")

def section(name, fn):
    try:
        fn()
    except Exception as e:
        print(f"\n== {name}: FAILED ({e})")
        traceback.print_exc(limit=1)

for proj in PROJECTS:
    print("\n" + "#" * 72 + f"\n# {proj}\n" + "#" * 72)
    P = ("cases.project.project_id", [proj])

    section("methylation", lambda: show("DNA methylation files (all platforms)",
        facets("files", flt(P, ("data_category", ["DNA Methylation"])),
               ["data_type", "access", "platform"])))

    for dt in ["Masked Intensities", "Methylation Beta Value"]:
        section(dt, lambda dt=dt: show(f"450K '{dt}': access and sample type",
            facets("files", flt(P, ("data_type", [dt]), ("platform", [P450])),
                   ["access", "cases.samples.sample_type"])))

    section("copy number", lambda: show("Copy-number files",
        facets("files", flt(P, ("data_category", ["Copy Number Variation"])),
               ["data_type", "access"])))

    def paired():
        b = hits("files", flt(P, ("data_type", ["Methylation Beta Value"]), ("platform", [P450]),
                              ("cases.samples.sample_type", ["Primary Tumor"])), ["cases.submitter_id"])
        c = hits("files", flt(P, ("data_type", ["Masked Copy Number Segment"]),
                              ("cases.samples.sample_type", ["Primary Tumor"])), ["cases.submitter_id"])
        sb = {x["cases"][0]["submitter_id"] for x in b}
        sc = {x["cases"][0]["submitter_id"] for x in c}
        print(f"\n== Patients with primary-tumor 450K betas: {len(sb)}; masked CN segments: {len(sc)}; both: {len(sb & sc)}")
    section("pairing", paired)

    section("treatment facets", lambda: show("Treatment / stage / vital status (GDC clinical)",
        facets("cases", flt(("project.project_id", [proj])),
               ["diagnoses.treatments.treatment_type", "diagnoses.treatments.treatment_or_therapy",
                "diagnoses.treatments.therapeutic_agents", "diagnoses.ajcc_pathologic_stage",
                "demographic.vital_status"])))

    def counts():
        cs = hits("cases", flt(("project.project_id", [proj])),
                  ["submitter_id", "demographic.vital_status",
                   "diagnoses.treatments.treatment_type", "diagnoses.treatments.treatment_or_therapy",
                   "diagnoses.treatments.therapeutic_agents"])
        n = collections.Counter()
        for c in cs:
            rad = chemo = cis = rec = False
            for d in c.get("diagnoses") or []:
                for t in d.get("treatments") or []:
                    yn = (t.get("treatment_or_therapy") or "").lower()
                    tt = (t.get("treatment_type") or "").lower()
                    ag = (t.get("therapeutic_agents") or "").lower()
                    rec |= yn in ("yes", "no")
                    if yn == "yes":
                        rad |= "radiation" in tt
                        chemo |= ("pharmaceutical" in tt) or ("chemo" in tt)
                        cis |= "cisplatin" in ag
            n["cases"] += 1
            n["treatment recorded (yes/no)"] += rec
            n["radiation"] += rad
            n["radiation + any chemo"] += rad and chemo
            n["radiation + cisplatin"] += rad and cis
            n["radiation only"] += rad and not chemo
            n["dead"] += (c.get("demographic") or {}).get("vital_status") == "Dead"
        print("\n== Patient-level counts (GDC harmonized clinical)")
        for k, v in n.items():
            print(f"  {k:<32} {v}")
    section("patient counts", counts)
print("\nDONE")
