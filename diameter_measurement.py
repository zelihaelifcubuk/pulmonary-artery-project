"""
diameter_measurement.py  (step 5, pulmonary artery version)
===========================================================
Measures the vessel cross-section on every slice of the MPA, LPA and RPA stacks.

Input  (from cross_sections.py, in the case output folder):
    slices_mask_<seg>.npz, labels_anatomy_<seg>.npz, centerline_pts_<seg>.npz
    (seg = mpa | lpa | rpa),  cross_sections_meta.json

Output:
    pa_diameters.csv      one row per slice and segment
    pipeline_mode.json    runtime, per-segment maximum and LANDMARK diameters, and the
                          ascending aorta / PA:Ao ratio are appended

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
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull
from skimage.measure import find_contours, label as sk_label, regionprops
import SimpleITK as sitk

SEGMENTS = {                  # vessel name -> (file stem, region id used in labels_anatomy)
    "MPA": ("mpa", 1),
    "LPA": ("lpa", 2),
    "RPA": ("rpa", 3),
}
REGION_NAMES = {1: "Main Pulmonary Artery", 2: "Left Pulmonary Artery",
                3: "Right Pulmonary Artery"}

MAX_AREA_MM2   = 4000.0  # larger cross-section (~71 mm equivalent diameter) = unreliable slice
MAX_ELONGATION = 1.55    # longest (Feret) / area-equivalent diameter above this = unreliable slice
                         # (cross_sections.py trims the ends with a moment-based ratio <= 1.40)

# ── Landmark measurement (the value compared with clinical thresholds and readers) ──
# Clinical PA thresholds refer to ONE position, not to the maximum over the whole vessel.
# Landmark = median over a short window centred at a fixed arc distance from the
# bifurcation (MPA: proximal to it, LPA/RPA: distal to it). Distances are to be agreed
# with the clinical reader; the maximum over all slices is still reported separately.
LANDMARK_MM = {"MPA": 15.0, "LPA": 15.0, "RPA": 15.0}
LANDMARK_HALF_WINDOW_MM = 2.5
LANDMARK_MIN_VALID_FRACTION = 0.6   # at least this share of the window slices must be valid

# ── Reliability flags ──
# A branch whose partition volume is far below the other branch's is probably
# under-segmented (seen in s1365: the mask covered only a strip of a contrast-filled LPA).
BRANCH_RATIO_RANGE = (0.4, 2.5)     # accepted LPA / RPA voxel ratio

# ── Contrast status (median HU in the core of the PA mask) ──
# In contrast scans the mask stops at the contrast edge (lumen); in non-contrast scans blood
# and wall look alike and the mask follows the outer wall (about 3 mm larger in this cohort).
CONTRAST_HU   = 150.0               # >= : arterial contrast
NONCONTRAST_HU = 80.0               # <  : non-contrast; in between: weak / uncertain

# Primary diameter for thresholds and reader comparison. The trunk is oval, so the longest
# (Feret) diameter is ~3 mm above the area-equivalent one; clinicians measure closer to the latter.
PRIMARY_MEASURE = "equivalent_mm"

# ── Ascending aorta (for the PA:Ao ratio) ──
# Measured on the AXIAL slice through the MPA landmark point, as in clinical practice.
AORTA_MIN_AREA_MM2 = 100.0          # ignore blobs smaller than this (~11 mm diameter)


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


def extract_pa_contour(mask_slice: np.ndarray, max_area_px: float = np.inf) -> Optional[np.ndarray]:
    """Contour (N, 2) in (x, y) pixel coordinates of the vessel at the slice centre."""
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
    else:   # centerline point just outside the vessel: take the biggest plausible blob
        candidates = [r for r in regions if r.area <= max_area_px]
        if not candidates:
            return None
        target_label = max(candidates, key=lambda r: r.area).label

    component = (labeled == target_label)
    keep      = binary_dilation(component, structure=np.ones((3, 3)), iterations=1)
    cleaned   = np.where(keep, mask_slice, 0.0).astype(np.float64)

    # pad with zeros so a vessel touching the slice border still gives a CLOSED contour
    raw = [c - 1.0 for c in find_contours(np.pad(cleaned, 1), level=0.5)]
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
    max_area_px = MAX_AREA_MM2 / spacing_mm ** 2
    for i in range(mask_stack.shape[0]):
        region_id   = int(labels_stack[i])
        region_name = REGION_NAMES.get(region_id, "Unknown")

        contour = extract_pa_contour(mask_stack[i], max_area_px)
        if contour is None:
            records.append(_empty_record(i, region_id, region_name))
            continue

        d       = compute_major_diameter_px(contour)
        area_px = _contour_area(contour)
        if _elongation_ratio(d["major_px"], area_px) > MAX_ELONGATION or area_px > max_area_px:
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
# STEP 3b  -  Landmark diameter and ascending aorta (PA:Ao)
# ══════════════════════════════════════════════════════════════════════════════
def load_case_qa(output_dir: str) -> dict:
    """qa_records/<case>_qa.json written by cross_sections.py ({} if missing)."""
    import glob
    files = glob.glob(os.path.join(output_dir, "qa_records", "*_qa.json"))
    if not files:
        return {}
    with open(files[0]) as f:
        return json.load(f)


def reliability_flags(qa: dict) -> dict:
    """{vessel: [reasons]}: trimming failed, or branch volume implausible vs the other side."""
    flags = {v: [] for v in SEGMENTS}
    for v, (stem, _) in SEGMENTS.items():
        seg = qa.get("segments", {}).get(stem, {})
        if seg and not seg.get("trim_ok", True):
            flags[v].append("trimming failed")
    pv = qa.get("partition_voxels", {})
    if pv.get("lpa") and pv.get("rpa"):
        ratio = pv["lpa"] / pv["rpa"]
        lo, hi = BRANCH_RATIO_RANGE
        if ratio < lo:
            flags["LPA"].append(f"LPA/RPA volume ratio {ratio:.2f} < {lo}: possible under-segmentation")
        elif ratio > hi:
            flags["RPA"].append(f"LPA/RPA volume ratio {ratio:.2f} > {hi}: possible RPA under-segmentation")
    return flags


def contrast_status(output_dir: str) -> dict:
    """Median HU in the PA mask core (3 voxels eroded) and a contrast class."""
    from scipy.ndimage import binary_erosion
    ct_p, pa_p = (os.path.join(output_dir, f) for f in ("resampled_ct.nii.gz", "pa.nii.gz"))
    if not (os.path.isfile(ct_p) and os.path.isfile(pa_p)):
        return {"pa_core_hu": None, "class": "unknown"}
    ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_p))   # a copy: a view of a temporary image segfaults
    core = binary_erosion(sitk.GetArrayFromImage(sitk.ReadImage(pa_p)) > 0, iterations=3)
    if not core.any():
        return {"pa_core_hu": None, "class": "unknown"}
    hu = float(np.median(ct[core]))
    cls = ("contrast" if hu >= CONTRAST_HU else
           "non-contrast" if hu < NONCONTRAST_HU else "weak/uncertain")
    return {"pa_core_hu": round(hu, 1), "class": cls}


def landmark_measurement(records: list[dict], dist_bif: np.ndarray, vessel: str) -> dict:
    """Median diameters over LANDMARK_MM[vessel] +/- LANDMARK_HALF_WINDOW_MM from the bifurcation."""
    return window_measurement(records, dist_bif, LANDMARK_MM[vessel])


def window_measurement(records: list[dict], dist_bif: np.ndarray, target: float) -> dict:
    """Median diameters over target +/- LANDMARK_HALF_WINDOW_MM (arc length from the bifurcation)."""
    in_win = [r for r in records
              if abs(dist_bif[r["slice_index"]] - target) <= LANDMARK_HALF_WINDOW_MM]
    out = {"landmark_mm_from_bifurcation": round(float(target), 2), "window_slices": len(in_win),
           "valid_slices": 0, "longest_mm": None, "perpendicular_mm": None,
           "equivalent_mm": None, "point_mm": None, "ok": False}
    if not in_win:
        out["note"] = "landmark outside the measured (trimmed) range"
        return out
    valid = [r for r in in_win if not np.isnan(r["diameter_mm"])]
    out["valid_slices"] = len(valid)
    if len(valid) < LANDMARK_MIN_VALID_FRACTION * len(in_win) or not valid:
        out["note"] = "too few valid slices in the landmark window"
        return out
    centre = min(in_win, key=lambda r: abs(dist_bif[r["slice_index"]] - target))
    out.update(
        longest_mm=round(float(np.median([r["diameter_mm"] for r in valid])), 2),
        perpendicular_mm=round(float(np.median([r["perp_mm"] for r in valid])), 2),
        equivalent_mm=round(float(np.median([r["eq_diameter_mm"] for r in valid])), 2),
        centre_slice_index=int(centre["slice_index"]), ok=True)
    return out


def _min_width_mm(points_xy: np.ndarray, pixel_mm: float = 0.0) -> float:
    """Smallest caliper width (minimum Feret diameter) of a 2-D point set.
    For pixel centres pass pixel_mm: the width between centres misses half a pixel per side."""
    try:
        hull = points_xy[ConvexHull(points_xy).vertices]
    except Exception:
        return float("nan")
    best = np.inf
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        n = np.linalg.norm(e)
        if n == 0:
            continue
        normal = np.array([-e[1], e[0]]) / n
        proj = hull @ normal
        best = min(best, proj.max() - proj.min())
    return float(best) + pixel_mm


def ascending_aorta_at(point_mm, aorta_path: str) -> dict:
    """Ascending aorta on the axial slice through point_mm: the most anterior aortic blob."""
    out = {"ok": False}
    if point_mm is None or not os.path.isfile(aorta_path):
        out["note"] = "no landmark point or no aorta mask"
        return out
    img = sitk.ReadImage(aorta_path)
    arr = sitk.GetArrayViewFromImage(img) > 0                      # (Z, Y, X)
    idx = img.TransformPhysicalPointToContinuousIndex([float(c) for c in point_mm])
    k   = int(round(idx[2]))
    if not 0 <= k < arr.shape[0]:
        out["note"] = "landmark slice outside the aorta mask"
        return out
    sx, sy, _ = img.GetSpacing()
    lab = sk_label(arr[k], connectivity=2)
    blobs = []
    for r in regionprops(lab):
        area = r.area * sx * sy
        if area < AORTA_MIN_AREA_MM2:
            continue
        cy, cx = r.centroid
        y_phys = img.TransformContinuousIndexToPhysicalPoint((cx, cy, k))[1]   # LPS: small y = anterior
        blobs.append((y_phys, area, r))
    if not blobs:
        out["note"] = "no aortic cross-section on this axial slice"
        return out
    y_phys, area, r = min(blobs, key=lambda b: b[0])                # most anterior = ascending
    # sub-pixel outline of the blob (edge at the 0.5 level), so the caliper width is not
    # quantised to whole pixels
    # light smoothing removes the pixel staircase that would quantise the width to whole pixels
    blob = gaussian_filter(np.pad(lab == r.label, 3).astype(float), sigma=0.7)
    outline = max(find_contours(blob, 0.5), key=len) - 3.0
    pts_xy = outline[:, ::-1] * np.array([sx, sy])
    cy, cx = r.centroid
    centroid = img.TransformContinuousIndexToPhysicalPoint((cx, cy, k))    # for the report figure
    out.update(ok=True, axial_slice=k, n_aortic_blobs=len(blobs),
               centroid_mm=[round(float(c), 2) for c in centroid],
               area_mm2=round(area, 1),
               equivalent_mm=round(2.0 * np.sqrt(area / np.pi), 2),
               min_width_mm=round(_min_width_mm(pts_xy), 2))
    # n_aortic_blobs is informational only: the aorta mask may cover just a fragment of the
    # descending aorta (< AORTA_MIN_AREA_MM2), which is harmless because the most anterior
    # blob is the one measured. A real problem shows as an implausible size instead.
    if not 20.0 <= out["equivalent_mm"] <= 60.0:
        out["ok"] = False
        out["note"] = f"implausible ascending aorta diameter {out['equivalent_mm']} mm"
    return out


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4  -  CSV export
# ══════════════════════════════════════════════════════════════════════════════
AXIAL_SEARCH_MM = 3.0        # caliper lines are tried this far along the trunk on either side


def _chord_mm(mask2d: np.ndarray, p_xy, u_xy, spacing: float, step: float = 0.25,
              max_mm: float = 80.0):
    """Length (mm) of the mask run through p along direction u (both in pixel x, y), with the
    edge at the 0.5 level of the linearly interpolated mask. Returns (length, end1, end2)."""
    m = mask2d.astype(float)
    def walk(sign):
        t = 0.0
        while t * spacing < max_mm:
            q = p_xy + sign * (t + step) * u_xy
            if map_coordinates(m, [[q[1]], [q[0]]], order=1, cval=0.0)[0] < 0.5:
                return t
            t += step
        return t
    a, b = walk(1), walk(-1)
    return (a + b) * spacing, p_xy + a * u_xy, p_xy - b * u_xy


def bifurcation_level(output_dir: str, bif_mm, records: list, dist_bif, pts, mpa_flags) -> dict:
    """Literature-standard MPA landmark: the axial slice at the level of the PA bifurcation
    (Truong et al. 2012, Framingham; Lee et al. 2015; Kauhanen et al. 2021).

    axial : on that axial slice, the widest MPA diameter perpendicular to the long axis of the
            trunk (Lee et al. 2015): caliper lines on the PA mask, perpendicular to the MPA
            centerline direction projected onto the slice, within +/- AXIAL_SEARCH_MM along the
            trunk around the centre of the MPA section. The MPA part of pa_partition.nii.gz only
            locates the trunk; it is not measured, because near the bifurcation the partition
            boundary can cut through the trunk. The ascending aorta is measured on the same slice.
            This is how the published reference values were measured.
    perp  : the same position measured perpendicular to the centerline, as in the rest of the
            pipeline: median over +/- LANDMARK_HALF_WINDOW_MM around the MPA centerline point
            closest to the centre of the axial MPA section.
    """
    out = {"ok": False, "point_mm": None if bif_mm is None else [round(float(c), 2) for c in bif_mm]}
    part_path = os.path.join(output_dir, "pa_partition.nii.gz")
    if bif_mm is None or not os.path.isfile(part_path):
        out["note"] = "no bifurcation point or no pa_partition.nii.gz"
        return out
    img  = sitk.ReadImage(part_path)
    part = sitk.GetArrayFromImage(img)                              # (Z, Y, X)
    k    = int(round(img.TransformPhysicalPointToContinuousIndex([float(c) for c in bif_mm])[2]))
    if not 0 <= k < part.shape[0]:
        out["note"] = "bifurcation slice outside the image"
        return out
    sx, sy, _ = img.GetSpacing()
    regs = [r for r in regionprops(sk_label(part[k] == 1, connectivity=2))
            if r.area * sx * sy >= AORTA_MIN_AREA_MM2]
    out["axial_slice"] = k
    if not regs:
        out["note"] = "no MPA cross-section on the bifurcation slice"
        return out
    r = max(regs, key=lambda q: q.area)
    cy, cx = r.centroid
    centre = np.array(img.TransformContinuousIndexToPhysicalPoint((cx, cy, k)))
    axial = {"mpa_centroid_mm": [round(float(c), 2) for c in centre]}

    # trunk direction from the MPA centerline around the point nearest to the section centre
    pa_img = sitk.ReadImage(os.path.join(output_dir, "pa.nii.gz"))
    pa_sl  = sitk.GetArrayFromImage(pa_img)[k] > 0
    if pts is None or len(pts) < 3:
        out["note"] = "no MPA centerline"
        return out
    pts = np.asarray(pts)
    i = int(np.argmin(np.linalg.norm(pts - centre, axis=1)))
    ia = np.array(img.TransformPhysicalPointToContinuousIndex(pts[max(i - 10, 0)].tolist()))
    ib = np.array(img.TransformPhysicalPointToContinuousIndex(pts[min(i + 10, len(pts) - 1)].tolist()))
    t_xy = (ib - ia)[:2]
    if np.linalg.norm(t_xy) < 1e-6:
        t_xy = np.array([1.0, 0.0])                 # trunk runs straight through the slice
    t_xy = t_xy / np.linalg.norm(t_xy)
    u_xy = np.array([-t_xy[1], t_xy[0]])
    best = (0.0, None, None)
    for off in np.arange(-AXIAL_SEARCH_MM, AXIAL_SEARCH_MM + 1e-6, 0.5):
        q = np.array([cx, cy]) + (off / sx) * t_xy
        L, e1, e2 = _chord_mm(pa_sl, q, u_xy, sx)
        if L > best[0]:
            best = (L, e1, e2)
    to_mm = lambda e: [round(float(c), 2) for c in img.TransformContinuousIndexToPhysicalPoint(
        (float(e[0]), float(e[1]), k))]
    axial.update(mpa_diameter_mm=round(best[0], 2),
                 caliper_ends_mm=[to_mm(best[1]), to_mm(best[2])] if best[1] is not None else None)

    ao = ascending_aorta_at(bif_mm, os.path.join(output_dir, "resampled_aorta.nii.gz"))
    axial["aorta"] = ao
    if ao.get("ok"):
        axial["pa_ao_ratio"] = round(axial["mpa_diameter_mm"] / ao["min_width_mm"], 3)
    out["axial"] = axial

    # perpendicular measurement at the same position
    perp = {"ok": False}
    if dist_bif is not None:
        perp = window_measurement(records, dist_bif, float(dist_bif[i]))
        if perp["ok"] and mpa_flags:
            perp["ok"], perp["note"] = False, "; ".join(mpa_flags)
        if perp["ok"]:
            perp["point_mm"] = [round(float(c), 2) for c in pts[perp["centre_slice_index"]]]
            if ao.get("ok"):
                perp["pa_ao_ratio"] = round(perp["equivalent_mm"] / ao["equivalent_mm"], 3)
    out["perpendicular"] = perp
    out["ok"] = True
    return out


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
            # end points of the measured diameters, slice pixel coordinates (x = col, y = row);
            # A-B = longest diameter, C-D = perpendicular diameter. Used by the report.
            **{f"{n}_{ax}_px": (round(float(r[f"pt_{n.lower()}"][j]), 3)
                                if r[f"pt_{n.lower()}"] is not None else "")
               for n in "ABCD" for j, ax in enumerate("xy")},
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
    mpa_recs, mpa_dist = [], None
    flags = reliability_flags(load_case_qa(output_dir))
    for vessel, (stem, _) in SEGMENTS.items():
        print(f"\n  [{vessel}]")
        mask, labels, pts = load_stacks(output_dir, stem)
        recs = measure_all_slices(mask, labels, spacing_mm)
        dist_path = os.path.join(output_dir, f"centerline_dist_{stem}.npz")
        dist_bif  = np.load(dist_path)["data"] if os.path.isfile(dist_path) else None
        for r in recs:
            r["vessel"] = vessel
        all_records += recs
        pts_by_vessel[vessel] = pts
        if vessel == "MPA":
            mpa_recs, mpa_dist = recs, dist_bif

        valid = [r for r in recs if not np.isnan(r["diameter_mm"])]
        if valid:
            best = max(valid, key=lambda r: r["diameter_mm"])
            summary[vessel] = {"max_diameter_mm": round(best["diameter_mm"], 2),
                               "max_slice_index": best["slice_index"],
                               "valid_slices": len(valid), "total_slices": len(recs)}
        else:
            summary[vessel] = {"max_diameter_mm": None, "max_slice_index": None,
                               "valid_slices": 0, "total_slices": len(recs)}
        if dist_bif is not None:
            lm = landmark_measurement(recs, dist_bif, vessel)
            if lm["ok"] and flags[vessel]:
                lm["ok"] = False
                lm["note"] = "; ".join(flags[vessel])
            if lm["ok"]:
                lm["point_mm"] = [round(float(c), 2) for c in pts[lm["centre_slice_index"]]]
            summary[vessel]["landmark"] = lm
            summary[vessel]["flags"] = flags[vessel]
            print(f"  Landmark ({lm['landmark_mm_from_bifurcation']:g} mm from bifurcation): "
                  + (f"longest {lm['longest_mm']} mm, equivalent {lm['equivalent_mm']} mm"
                     if lm["ok"] else f"not measured ({lm.get('note')})"))
        else:
            print("  [WARN] centerline_dist file missing: re-run cross_sections.py for landmarks.")

    # PA:Ao on the axial slice through the MPA landmark
    mpa_lm = summary.get("MPA", {}).get("landmark", {})
    ao = ascending_aorta_at(mpa_lm.get("point_mm"),
                            os.path.join(output_dir, "resampled_aorta.nii.gz"))
    if ao["ok"] and mpa_lm.get("ok"):
        ao["pa_ao_ratio"] = round(mpa_lm["equivalent_mm"] / ao["equivalent_mm"], 3)
        print(f"\n  Ascending aorta: equivalent {ao['equivalent_mm']} mm, "
              f"min width {ao['min_width_mm']} mm | PA:Ao = {ao['pa_ao_ratio']}")
    else:
        print(f"\n  [WARN] PA:Ao not computed: {ao.get('note', 'MPA landmark missing')}")
    summary["ascending_aorta"] = ao

    # Literature-standard landmark: axial level of the PA bifurcation
    bif = None
    try:
        with open(os.path.join(output_dir, "pipeline_mode.json")) as f:
            bif = json.load(f).get("centerline", {}).get("bifurcation_point_mm")
    except (OSError, ValueError):
        pass
    bl = bifurcation_level(output_dir, bif, mpa_recs, mpa_dist, pts_by_vessel.get("MPA"),
                           flags.get("MPA", []))
    summary["bifurcation_level"] = bl
    if bl["ok"]:
        ax, pp = bl["axial"], bl["perpendicular"]
        print(f"  Bifurcation level (axial slice {bl['axial_slice']}): MPA axial diameter "
              f"{ax['mpa_diameter_mm']} mm, aorta {ax['aorta'].get('min_width_mm')} mm, "
              f"PA:Ao {ax.get('pa_ao_ratio')}")
        print(f"    perpendicular at {pp.get('landmark_mm_from_bifurcation')} mm from bifurcation: "
              + (f"equivalent {pp['equivalent_mm']} mm" if pp.get("ok") else f"not measured ({pp.get('note')})"))
    else:
        print(f"  [WARN] bifurcation-level landmark not measured: {bl.get('note')}")
    summary["contrast"] = contrast_status(output_dir)
    summary["primary_measure"] = PRIMARY_MEASURE
    print(f"  Contrast: {summary['contrast']['class']} "
          f"(PA core {summary['contrast']['pa_core_hu']} HU) | primary measure: {PRIMARY_MEASURE}")

    df = export_csv(all_records, os.path.join(output_dir, "pa_diameters.csv"), pts_by_vessel)

    print("\n" + "=" * 60)
    print("Summary (longest diameter)")
    print("-" * 60)
    for vessel, s in summary.items():
        if vessel not in SEGMENTS:
            continue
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