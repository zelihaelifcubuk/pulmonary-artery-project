"""
diameter_measurement.py  (step 5, pulmonary artery version)
===========================================================
Measures the lumen cross-section on every slice of the MPA, LPA and RPA stacks.

Input  (from cross_sections.py, in the case output folder):
    slices_mask_<seg>.npz, labels_anatomy_<seg>.npz, centerline_pts_<seg>.npz
    (seg = mpa | lpa | rpa),  cross_sections_meta.json

Output:
    pa_diameters.csv      one row per slice and segment
    pipeline_mode.json    runtime and per-segment maximum diameters are appended

Per slice: sub-pixel contour -> longest (Feret) diameter via the convex hull ->
perpendicular diameter -> contour area and area-equivalent diameter.
Slices that fail the shape checks are written with empty measurement cells.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib.path import Path
from scipy.ndimage import binary_dilation
from scipy.spatial import ConvexHull
from skimage.measure import find_contours, label as sk_label, regionprops

SEGMENTS = {                  # vessel name -> (file stem, region id used in labels_anatomy)
    "MPA": ("mpa", 1),
    "LPA": ("lpa", 2),
    "RPA": ("rpa", 3),
}
REGION_NAMES = {1: "Main Pulmonary Artery", 2: "Left Pulmonary Artery",
                3: "Right Pulmonary Artery"}

MAX_AREA_PX    = 4000    # larger lumen area (px; ~71 mm equivalent diameter at 1 mm/px) = unreliable slice
MAX_ELONGATION = 1.55    # longest diameter / area-equivalent diameter above this = unreliable slice


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1  -  Data loading
# ══════════════════════════════════════════════════════════════════════════════
def load_stacks(main_dir: str, stem: str):
    paths = [os.path.join(main_dir, f"{prefix}_{stem}.npz")
             for prefix in ("slices_mask", "labels_anatomy", "centerline_pts")]
    for p in paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Expected file not found: {p}")
    mask_stack   = np.load(paths[0])["data"]
    labels_stack = np.load(paths[1])["data"]
    pts          = np.load(paths[2])["data"]
    n, h, w = mask_stack.shape
    print(f"  Loaded {n:,} slices  ({h}x{w} px)")
    return mask_stack, labels_stack, pts


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2  -  Sub-pixel contour extraction
# ══════════════════════════════════════════════════════════════════════════════
def _polygon_area(points_rc: np.ndarray) -> float:
    y, x = points_rc[:, 0], points_rc[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def extract_pa_contour(mask_slice: np.ndarray) -> Optional[np.ndarray]:
    """Contour (N, 2) in (x, y) pixel coordinates of the lumen at the slice centre."""
    binary = (mask_slice > 0.5).astype(np.uint8)
    if binary.sum() == 0:
        return None

    labeled = sk_label(binary, connectivity=2)
    regions = regionprops(labeled)
    if not regions:
        return None

    center_rc = ((mask_slice.shape[0] - 1) / 2.0, (mask_slice.shape[1] - 1) / 2.0)
    cy, cx = int(round(center_rc[0])), int(round(center_rc[1]))
    center_label = int(labeled[cy, cx])

    if center_label != 0:
        target_label = center_label
    else:   # centerline point just outside the lumen: take the biggest plausible blob
        candidates = [r for r in regions if r.area <= MAX_AREA_PX]
        if not candidates:
            return None
        target_label = max(candidates, key=lambda r: r.area).label

    component = (labeled == target_label)
    keep      = binary_dilation(component, structure=np.ones((3, 3)), iterations=1)
    cleaned   = np.where(keep, mask_slice, 0.0).astype(np.float64)

    raw = find_contours(cleaned, level=0.5)
    if not raw:
        return None
    containing = [c for c in raw if Path(c).contains_point(center_rc)]
    best_rc    = max(containing or raw, key=_polygon_area)
    contour    = best_rc[:, ::-1].astype(np.float64)       # (row, col) -> (x, y)
    return contour if len(contour) >= 3 else None


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3  -  Longest + perpendicular diameter, area
# ══════════════════════════════════════════════════════════════════════════════
def compute_major_diameter_px(contour_pts: np.ndarray) -> dict:
    try:
        hull         = ConvexHull(contour_pts)
        hull_pts     = contour_pts[hull.vertices]
        hull_indices = hull.vertices
    except Exception:
        hull_pts     = contour_pts
        hull_indices = np.arange(len(contour_pts))

    diff = hull_pts[:, np.newaxis, :] - hull_pts[np.newaxis, :, :]
    sq_d = (diff ** 2).sum(axis=2)
    vi_a, vi_b = np.unravel_index(np.argmax(sq_d), sq_d.shape)
    return dict(major_px=float(np.sqrt(sq_d[vi_a, vi_b])),
                idx_a=int(hull_indices[vi_a]), idx_b=int(hull_indices[vi_b]))


def compute_perpendicular_diameter_px(contour_pts: np.ndarray, pt_a, pt_b) -> dict:
    pt_a, pt_b = np.asarray(pt_a, float), np.asarray(pt_b, float)
    direction = pt_b - pt_a
    norm = np.linalg.norm(direction)
    if norm == 0:
        return dict(perp_px=0.0, pt_c=tuple(pt_a), pt_d=tuple(pt_b))
    direction /= norm
    perp_dir = np.array([-direction[1], direction[0]])

    try:
        hull_pts = contour_pts[ConvexHull(contour_pts).vertices]
    except Exception:
        hull_pts = contour_pts

    proj = hull_pts @ perp_dir
    vi_c, vi_d = int(np.argmin(proj)), int(np.argmax(proj))
    return dict(perp_px=float(proj[vi_d] - proj[vi_c]),
                pt_c=tuple(hull_pts[vi_c]), pt_d=tuple(hull_pts[vi_d]))


def _contour_area(contour_pts: np.ndarray) -> float:
    x, y = contour_pts[:, 0], contour_pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _elongation_ratio(major_px: float, area_px: float) -> float:
    if area_px < 1.0:
        return 999.0
    d_eff = 2.0 * np.sqrt(area_px / np.pi)
    return major_px / d_eff if d_eff > 0 else 999.0


def _empty_record(i, region_id, region_name) -> dict:
    nan = float("nan")
    return dict(slice_index=i, region_id=region_id, region_name=region_name,
                diameter_mm=nan, diameter_px=nan, perp_mm=nan, perp_px=nan,
                area_mm2=nan, eq_diameter_mm=nan,
                pt_a=None, pt_b=None, pt_c=None, pt_d=None, contour_pts=None)


def measure_all_slices(mask_stack: np.ndarray, labels_stack: np.ndarray,
                       spacing_mm: float = 1.0) -> list[dict]:
    records = []
    for i in range(mask_stack.shape[0]):
        region_id   = int(labels_stack[i])
        region_name = REGION_NAMES.get(region_id, "Unknown")

        contour = extract_pa_contour(mask_stack[i])
        if contour is None:
            records.append(_empty_record(i, region_id, region_name))
            continue

        d       = compute_major_diameter_px(contour)
        area_px = _contour_area(contour)
        if _elongation_ratio(d["major_px"], area_px) > MAX_ELONGATION or area_px > MAX_AREA_PX:
            records.append(_empty_record(i, region_id, region_name))
            continue

        pt_a = tuple(contour[d["idx_a"]])
        pt_b = tuple(contour[d["idx_b"]])
        p    = compute_perpendicular_diameter_px(contour, pt_a, pt_b)

        records.append(dict(
            slice_index=i, region_id=region_id, region_name=region_name,
            diameter_mm=d["major_px"] * spacing_mm, diameter_px=d["major_px"],
            perp_mm=p["perp_px"] * spacing_mm, perp_px=p["perp_px"],
            area_mm2=area_px * spacing_mm ** 2,
            eq_diameter_mm=2.0 * np.sqrt(area_px / np.pi) * spacing_mm,
            pt_a=pt_a, pt_b=pt_b, pt_c=p["pt_c"], pt_d=p["pt_d"],
            contour_pts=contour,
        ))

    valid = [r for r in records if not np.isnan(r["diameter_mm"])]
    if valid:
        best = max(valid, key=lambda r: r["diameter_mm"])
        print(f"  Max diameter: {best['diameter_mm']:.2f} mm (slice {best['slice_index']}) | "
              f"valid slices: {len(valid)} / {len(records)}")
    else:
        print("  [WARN] No valid measurement on any slice.")
    return records


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4  -  CSV export
# ══════════════════════════════════════════════════════════════════════════════
def export_csv(records: list[dict], output_path: str,
               centerline_pts_by_vessel: dict = None) -> pd.DataFrame:
    """Column names up to Perp_World_Z_mm match the aortic CSV so generate_report can read it."""
    def _r(v):
        return round(v, 4) if not np.isnan(v) else ""

    rows = []
    for r in records:
        vessel = r["vessel"]
        wx = wy = wz = ""
        pts = (centerline_pts_by_vessel or {}).get(vessel)
        if pts is not None and r["slice_index"] < len(pts):
            wx, wy, wz = (round(float(c), 4) for c in pts[r["slice_index"]])
        rows.append({
            "Vessel":                    vessel,
            "Slice_Index":               r["slice_index"],
            "Anatomical_Region":         r["region_name"],
            "Longest_Diameter_mm":       _r(r["diameter_mm"]),
            "Perpendicular_Diameter_mm": _r(r["perp_mm"]),
            "World_X_mm":                wx,
            "World_Y_mm":                wy,
            "World_Z_mm":                wz,
            "Perp_World_X_mm":           wx,    # same centerline point per slice;
            "Perp_World_Y_mm":           wy,    # the report looks up the best-perp row separately
            "Perp_World_Z_mm":           wz,
            "Area_mm2":                  _r(r["area_mm2"]),
            "Equivalent_Diameter_mm":    _r(r["eq_diameter_mm"]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline JSON helper
# ══════════════════════════════════════════════════════════════════════════════
def _update_json(output_dir: str, updates: dict) -> None:
    path = os.path.join(output_dir, "pipeline_mode.json")
    try:
        data = {}
        if os.path.isfile(path):
            with open(path) as f:
                data = json.load(f)
        data.update(updates)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"  [WARN] Could not update pipeline_mode.json: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def measure_diameters(output_dir: str = None, spacing_mm: float = 1.0) -> pd.DataFrame:
    t_start = time.perf_counter()
    output_dir = os.path.abspath(output_dir or os.path.dirname(os.path.abspath(__file__)))

    print("=" * 60)
    print("Pulmonary Artery Diameter Measurement")
    print("=" * 60)

    meta_path = os.path.join(output_dir, "cross_sections_meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            spacing_mm = json.load(f)["spacing_mm"]
        print(f"  [META] spacing_mm = {spacing_mm} mm (from cross_sections_meta.json)")
    else:
        print(f"  [WARN] cross_sections_meta.json not found; using spacing_mm = {spacing_mm} mm")

    all_records, pts_by_vessel, summary = [], {}, {}
    for vessel, (stem, _) in SEGMENTS.items():
        print(f"\n  [{vessel}]")
        mask, labels, pts = load_stacks(output_dir, stem)
        recs = measure_all_slices(mask, labels, spacing_mm)
        for r in recs:
            r["vessel"] = vessel
        all_records += recs
        pts_by_vessel[vessel] = pts

        valid = [r for r in recs if not np.isnan(r["diameter_mm"])]
        if valid:
            best = max(valid, key=lambda r: r["diameter_mm"])
            summary[vessel] = {"max_diameter_mm": round(best["diameter_mm"], 2),
                               "max_slice_index": best["slice_index"],
                               "valid_slices": len(valid), "total_slices": len(recs)}
        else:
            summary[vessel] = {"max_diameter_mm": None, "max_slice_index": None,
                               "valid_slices": 0, "total_slices": len(recs)}

    df = export_csv(all_records, os.path.join(output_dir, "pa_diameters.csv"), pts_by_vessel)

    print("\n" + "=" * 60)
    print("Summary (longest diameter)")
    print("-" * 60)
    for vessel, s in summary.items():
        print(f"  {vessel}: max = {s['max_diameter_mm']} mm "
              f"(slice {s['max_slice_index']}), valid {s['valid_slices']}/{s['total_slices']}")
    print(f"  CSV rows : {len(df)}")
    print("=" * 60)

    elapsed = time.perf_counter() - t_start
    _update_json(output_dir, {"runtime_diameter_sec": round(elapsed, 2),
                              "diameter_summary": summary})
    print(f" PROCESS COMPLETED! Outputs saved to: {output_dir}")
    print(f" Total runtime: {elapsed:.2f} sec ({elapsed / 60:.2f} min)")
    print("=" * 60)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pulmonary artery diameter measurement (MPA / LPA / RPA) from cross-sections."
    )
    parser.add_argument("--output-dir", default=None,
                        help="Per-case output directory (default: this script's directory).")
    args = parser.parse_args()
    try:
        measure_diameters(output_dir=args.output_dir)
    except (ValueError, FileNotFoundError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)