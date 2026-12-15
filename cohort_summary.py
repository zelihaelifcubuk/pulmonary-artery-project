"""
cohort_summary.py
=================
Collects the per-case results of the pipeline into one table and prints cohort statistics.

    python cohort_summary.py

Input : outputs/<case>/pipeline_mode.json for every case with status OK in pa_mask_check.csv
        dataset/meta.csv (age, sex, study type)
Output: outputs/cohort_summary.csv  (one row per case) and statistics on screen,
        overall and split by contrast status.

The primary diameter is the area-equivalent diameter at the landmark (see
diameter_measurement.py, PRIMARY_MEASURE). A landmark value is blank when the segment
was flagged (trimming failed, implausible branch volume); the reason is in *_flag.
"""
import csv
import json
import os

import numpy as np

HERE      = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT  = os.path.join(HERE, "outputs")
CHECK_CSV = os.path.join(HERE, "pa_mask_check.csv")
META_CSV  = os.path.join(HERE, "dataset", "meta.csv")
VESSELS   = ("MPA", "LPA", "RPA")
MPA_THRESHOLD_MM = 29.0      # commonly used upper normal limit (axial, men); for orientation only


def _read_meta():
    if not os.path.isfile(META_CSV):
        return {}
    with open(META_CSV, encoding="utf-8-sig") as f:
        return {r["image_id"]: r for r in csv.DictReader(f, delimiter=";")}


def collect():
    meta = _read_meta()
    with open(CHECK_CSV) as f:
        cases = [r["case"] for r in csv.DictReader(f) if r["status"] == "OK"]
    rows, missing = [], []
    for c in cases:
        path = os.path.join(OUT_ROOT, c, "pipeline_mode.json")
        if not os.path.isfile(path):
            missing.append(c)
            continue
        with open(path) as f:
            d = json.load(f)
        ds = d.get("diameter_summary", {})
        cl = d.get("centerline", {})
        m  = meta.get(c, {})
        row = {"case": c, "age": m.get("age", ""), "sex": m.get("gender", ""),
               "study_type": m.get("study_type", ""),
               "contrast": ds.get("contrast", {}).get("class", ""),
               "pa_core_hu": ds.get("contrast", {}).get("pa_core_hu", ""),
               "sides_unambiguous": cl.get("sides_unambiguous", ""),
               "centerline_fallback": ",".join(cl.get("fallback_used", []))}
        for v in VESSELS:
            s  = ds.get(v, {})
            lm = s.get("landmark", {})
            ok = lm.get("ok", False)
            row[f"{v}_eq_mm"]   = lm.get("equivalent_mm") if ok else ""
            row[f"{v}_long_mm"] = lm.get("longest_mm") if ok else ""
            row[f"{v}_perp_mm"] = lm.get("perpendicular_mm") if ok else ""
            row[f"{v}_max_mm"]  = s.get("max_diameter_mm", "")
            row[f"{v}_flag"]    = "" if ok else (lm.get("note") or "not measured")
        ao = ds.get("ascending_aorta", {})
        row["Ao_eq_mm"] = ao.get("equivalent_mm", "") if ao.get("ok") else ""
        row["PA_Ao"]    = ao.get("pa_ao_ratio", "") if ao.get("ok") else ""
        row["Ao_flag"]  = "" if ao.get("ok") else ao.get("note", "not measured")
        # literature-standard landmark: axial level of the PA bifurcation
        bl = ds.get("bifurcation_level", {}) if ds.get("bifurcation_level", {}).get("ok") else {}
        ax, pp = bl.get("axial", {}), bl.get("perpendicular", {})
        bao = ax.get("aorta", {})
        row["MPA_bif_axial_mm"] = ax.get("mpa_diameter_mm", "")
        row["Ao_bif_axial_mm"]  = bao.get("min_width_mm", "") if bao.get("ok") else ""
        row["PA_Ao_bif_axial"]  = ax.get("pa_ao_ratio", "")
        row["MPA_bif_perp_eq_mm"] = pp.get("equivalent_mm", "") if pp.get("ok") else ""
        row["bif_perp_dist_mm"]   = pp.get("landmark_mm_from_bifurcation", "") if pp.get("ok") else ""
        row["PA_Ao_bif_perp"]     = pp.get("pa_ao_ratio", "") if pp.get("ok") else ""
        row["bif_flag"] = "" if bl else ds.get("bifurcation_level", {}).get("note", "not measured")
        row["usable_MPA_PAAo"] = bool(row["MPA_eq_mm"] != "" and row["PA_Ao"] != ""
                                      and row["sides_unambiguous"] is True)
        rows.append(row)
    return rows, missing


def _stats(values):
    v = np.array([float(x) for x in values if x not in ("", None)])
    if len(v) == 0:
        return "n= 0"
    q1, q3 = np.percentile(v, [25, 75])
    return (f"n={len(v):2d}  median {np.median(v):5.1f}  IQR {q1:5.1f}-{q3:5.1f}  "
            f"range {v.min():5.1f}-{v.max():5.1f}")


def report(rows, title):
    print(f"\n── {title} (n={len(rows)}) " + "─" * 30)
    for key in ("MPA_eq_mm", "MPA_long_mm", "MPA_max_mm", "LPA_eq_mm", "RPA_eq_mm",
                "Ao_eq_mm", "PA_Ao"):
        print(f"  {key:12s} {_stats(r[key] for r in rows)}")
    print("  At the level of the PA bifurcation (literature landmark):")
    for key in ("MPA_bif_axial_mm", "Ao_bif_axial_mm", "PA_Ao_bif_axial",
                "MPA_bif_perp_eq_mm", "bif_perp_dist_mm", "PA_Ao_bif_perp"):
        print(f"    {key:19s} {_stats(r[key] for r in rows)}")
    eq = [float(r["MPA_eq_mm"]) for r in rows if r["MPA_eq_mm"] != ""]
    ra = [float(r["PA_Ao"]) for r in rows if r["PA_Ao"] != ""]
    if eq:
        print(f"  MPA eq >= {MPA_THRESHOLD_MM:g} mm: {sum(x >= MPA_THRESHOLD_MM for x in eq)}/{len(eq)}"
              f"   |   PA:Ao > 1: {sum(x > 1 for x in ra)}/{len(ra)}")


def main():
    rows, missing = collect()
    if not rows:
        print("No results found.")
        return
    out = os.path.join(OUT_ROOT, "cohort_summary.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Cases with results: {len(rows)}   missing: {missing or 'none'}")
    flagged = [(r["case"], v, r[f"{v}_flag"]) for r in rows for v in VESSELS if r[f"{v}_flag"]]
    print("Flagged segments (landmark left blank):")
    for c, v, why in flagged:
        print(f"  {c} {v}: {why}")
    for r in rows:
        if r["Ao_flag"]:
            print(f"  {r['case']} Ao: {r['Ao_flag']}")
    fb = [(r["case"], r["centerline_fallback"]) for r in rows if r["centerline_fallback"]]
    print(f"Centerline fallbacks (checked acceptable if centred): {fb or 'none'}")

    report(rows, "All cases")
    for cls in ("contrast", "weak/uncertain", "non-contrast"):
        sub = [r for r in rows if r["contrast"] == cls]
        if sub:
            report(sub, f"Contrast class: {cls}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
