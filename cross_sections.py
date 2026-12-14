"""
cross_sections.py  (step 4, pulmonary artery version)
=====================================================
For each PA segment (MPA, LPA, RPA) samples CT and mask slices perpendicular
to the centerline, trims unreliable end slices, and saves everything as .npz.

Input  (in the case output folder):
    resampled_ct.nii.gz
    pa.nii.gz                                (step 2)
    centerline_mpa.vtp, centerline_lpa.vtp, centerline_rpa.vtp   (step 3)

Output:
    pa_partition.nii.gz            PA voxels labelled 1 = MPA, 2 = LPA, 3 = RPA
    slices_ct_<seg>.npz            (n, H, W) CT slices            seg = mpa | lpa | rpa
    slices_mask_<seg>.npz          (n, H, W) vessel-mask slices, linearly interpolated (only that segment's voxels)
    labels_anatomy_<seg>.npz       (n,) region label per slice (1 / 2 / 3)
    centerline_pts_<seg>.npz       (n, 3) centerline points in mm
    cross_sections_meta.json       slice size / spacing
    qa_records/<case>_qa.json      per-case QA; cohort_qa.csv one level up gets one row per case

The aortic version's arch / vertebra landmark logic is gone: the PA is split by the
centerline step, and each voxel is assigned to its nearest segment centerline here.
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import sys
import time

import numpy as np
import SimpleITK as sitk
import vtk
from scipy.ndimage import map_coordinates
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from vtk.util import numpy_support

# ══════════════════════════════════════════════════════════════════════════════
# 0. Configuration
# ══════════════════════════════════════════════════════════════════════════════
REGION = {"mpa": 1, "lpa": 2, "rpa": 3}          # also the labels in pa_partition.nii.gz
REGION_NAMES = {1: "MPA", 2: "LPA", 3: "RPA"}

# mm to ignore at the proximal / distal end of each segment (junction and valve regions)
SKIP_MM = {
    "mpa": (5.0, 5.0),    # (valve end, bifurcation end)
    "lpa": (5.0, 0.0),    # (bifurcation end, distal end)
    "rpa": (5.0, 0.0),
}

SLICE_SIZE = 160              # 160 px x 0.5 mm = 80 mm field of view (unchanged)
SPACING_MM = 0.5              # finer in-plane grid: less quantisation of the contour

STABILITY_WINDOW_MM = 5.0     # a run this long must be "valid" to mark the trim boundary
AREA_LO_FRACTION    = 0.60    # slice area vs. median of the middle third
AREA_HI_FRACTION    = 2.50
MAX_ELONGATION      = 1.40    # moment-based axis ratio (trimming only; a different, stricter
                              # measure than diameter_measurement's Feret / equivalent <= 1.55)


# ══════════════════════════════════════════════════════════════════════════════
# 1. Centerline loading
# ══════════════════════════════════════════════════════════════════════════════
def load_vtp_centerline(vtp_path: str):
    if not os.path.isfile(vtp_path):
        raise FileNotFoundError(f"Centerline not found: '{vtp_path}'. Run step 3 first.")
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(vtp_path)
    reader.Update()
    polydata = reader.GetOutput()

    pts = numpy_support.vtk_to_numpy(polydata.GetPoints().GetData())

    tangents_array = polydata.GetPointData().GetArray("FrenetTangent")
    if tangents_array:
        tangents = numpy_support.vtk_to_numpy(tangents_array)
    else:
        tangents = np.gradient(pts, axis=0)
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents = np.divide(tangents, norms, out=np.zeros_like(tangents), where=norms != 0)

    tangents = _smooth_tangents(tangents)
    print(f"  [INFO] Loaded {len(pts)} centerline points from VTP.")
    return pts, tangents


def _smooth_tangents(tangents: np.ndarray, window: int = 31, polyorder: int = 3) -> np.ndarray:
    n = len(tangents)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < polyorder + 2:
        return tangents
    smoothed = savgol_filter(tangents, window_length=w, polyorder=polyorder,
                             axis=0, mode="nearest")
    norms = np.linalg.norm(smoothed, axis=1, keepdims=True)
    return np.divide(smoothed, norms, out=np.zeros_like(smoothed), where=norms != 0)


def _step_mm(pts: np.ndarray) -> float:
    """Median distance between consecutive centerline points (0.5 mm after vmtk resampling)."""
    if len(pts) < 2:
        return 1.0
    return float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


# ══════════════════════════════════════════════════════════════════════════════
# 2. Assign every PA voxel to MPA / LPA / RPA
# ══════════════════════════════════════════════════════════════════════════════
def _voxels_to_physical(zyx: np.ndarray, image: sitk.Image) -> np.ndarray:
    xyz       = np.asarray(zyx, dtype=np.float64)[:, ::-1]
    spacing   = np.array(image.GetSpacing())
    origin    = np.array(image.GetOrigin())
    direction = np.array(image.GetDirection()).reshape(3, 3)
    return origin + (xyz * spacing) @ direction.T


def partition_pa_mask(pa_img: sitk.Image, branch_pts: dict) -> sitk.Image:
    """Label each PA voxel with the region of its nearest centerline point."""
    pa_arr = sitk.GetArrayFromImage(pa_img) > 0
    zyx    = np.argwhere(pa_arr)
    if len(zyx) == 0:
        raise ValueError("PA mask is empty.")
    phys = _voxels_to_physical(zyx, pa_img)

    all_pts = np.vstack([branch_pts[name] for name in REGION])
    owner   = np.concatenate([np.full(len(branch_pts[name]), REGION[name], dtype=np.uint8)
                              for name in REGION])
    _, nearest = cKDTree(all_pts).query(phys)

    part = np.zeros(pa_arr.shape, dtype=np.uint8)
    part[tuple(zyx.T)] = owner[nearest]
    out = sitk.GetImageFromArray(part)
    out.CopyInformation(pa_img)

    for name, lab in REGION.items():
        print(f"    {REGION_NAMES[lab]}: {int((part == lab).sum())} voxels")
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 3. Orthogonal plane construction and sampling
# ══════════════════════════════════════════════════════════════════════════════
def build_perpendicular_grid(center, tangent, slice_size=80, spacing_mm=1.0):
    t = tangent / np.linalg.norm(tangent)
    ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])

    u = np.cross(t, ref)
    u /= np.linalg.norm(u)
    v = np.cross(t, u)
    v /= np.linalg.norm(v)

    half = (slice_size - 1) / 2.0
    lin = np.linspace(-half, half, slice_size) * spacing_mm
    uu, vv = np.meshgrid(lin, lin, indexing="xy")

    return (center[np.newaxis, np.newaxis, :]
            + uu[:, :, np.newaxis] * u[np.newaxis, np.newaxis, :]
            + vv[:, :, np.newaxis] * v[np.newaxis, np.newaxis, :])


def _prep_volume(image: sitk.Image):
    """Pre-extract array and transform metadata for fast repeated sampling."""
    arr     = sitk.GetArrayFromImage(image).astype(np.float32)
    origin  = np.array(image.GetOrigin(),  dtype=np.float64)
    spacing = np.array(image.GetSpacing(), dtype=np.float64)
    inv_dir = np.linalg.inv(np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3))
    return arr, origin, spacing, inv_dir


def _sample_prepped(arr, origin, spacing, inv_dir, grid_hw3, order=1, cval=0.0):
    flat_xyz   = grid_hw3.reshape(-1, 3)
    idx_xyz    = ((flat_xyz - origin) @ inv_dir.T) / spacing
    coords_zyx = np.stack([idx_xyz[:, 2], idx_xyz[:, 1], idx_xyz[:, 0]], axis=0)
    values     = map_coordinates(arr, coords_zyx, order=order, mode="constant", cval=cval)
    return values.reshape(grid_hw3.shape[0], grid_hw3.shape[1])


# ══════════════════════════════════════════════════════════════════════════════
# 4. Valid-range detection (trims unreliable end slices)
# ══════════════════════════════════════════════════════════════════════════════
def detect_valid_measurement_range(mask_stack: np.ndarray, step_mm: float,
                                   skip_start_mm: float = 0.0, skip_end_mm: float = 0.0):
    """
    A slice is valid when its cross-section area is within [LO, HI] x the median area of the
    middle third and its shape is not too elongated. The range starts at the first run
    of valid slices from the proximal end and ends at the last run from the distal end,
    then skip_start_mm / skip_end_mm are cut off in addition.
    Interior slices are never removed, so a genuine stenosis or aneurysm in the middle
    of a segment stays inside the range.
    Returns (start_idx, end_idx, ok); ok=False means trimming failed and the full range is returned.
    """
    n = len(mask_stack)
    areas       = np.zeros(n)
    elongations = np.ones(n)

    for i, m in enumerate(mask_stack):
        binary = m > 0.5
        areas[i] = float(binary.sum())
        if areas[i] < 10:
            elongations[i] = 999.0
            continue
        ys, xs = np.where(binary)
        dy = (ys - ys.mean()).astype(float)
        dx = (xs - xs.mean()).astype(float)
        Ixx, Iyy, Ixy = (dx ** 2).mean(), (dy ** 2).mean(), (dx * dy).mean()
        trace, det = Ixx + Iyy, Ixx * Iyy - Ixy ** 2
        disc    = max(0.0, (trace / 2) ** 2 - det)
        lam_max = trace / 2 + np.sqrt(disc)
        lam_min = trace / 2 - np.sqrt(disc)
        elongations[i] = float(np.sqrt(lam_max / lam_min)) if lam_min > 1e-6 else 999.0

    mid = areas[n // 3: max(2 * n // 3, n // 3 + 1)]
    median_area = float(np.median(mid))
    valid = ((areas >= AREA_LO_FRACTION * median_area) &
             (areas <= AREA_HI_FRACTION * median_area) &
             (elongations <= MAX_ELONGATION))

    win = max(3, int(round(STABILITY_WINDOW_MM / step_mm)))
    if n <= win or median_area < 10:
        return 0, n - 1, False

    start = None
    for i in range(n - win + 1):                      # +1: the last window start is included
        if np.all(valid[i:i + win]):
            start = i
            break
    end = None
    for i in range(n - 1, win - 2, -1):
        if np.all(valid[i - win + 1:i + 1]):
            end = i
            break
    if start is None or end is None:                  # no stable run at all: trimming failed
        return 0, n - 1, False

    start = max(start, int(round(skip_start_mm / step_mm)))
    end   = min(end,   n - 1 - int(round(skip_end_mm / step_mm)))
    if end - start + 1 < win:
        return 0, n - 1, False
    return int(start), int(end), True


# ══════════════════════════════════════════════════════════════════════════════
# 5. One segment: sample, trim, save
# ══════════════════════════════════════════════════════════════════════════════
def process_segment(name: str, vtp_path: str, ct_pack: tuple, part_img: sitk.Image,
                    output_dir: str) -> dict:
    label = REGION[name]
    print("\n" + "─" * 60)
    print(f" [{REGION_NAMES[label]}]")
    print("─" * 60)

    pts, tangents = load_vtp_centerline(vtp_path)
    n_raw   = len(pts)
    step_mm = _step_mm(pts)

    part_arr = sitk.GetArrayFromImage(part_img)
    seg_mask = sitk.GetImageFromArray((part_arr == label).astype(np.uint8))
    seg_mask.CopyInformation(part_img)
    m_arr, m_orig, m_sp, m_idir = _prep_volume(seg_mask)
    ct_arr, ct_orig, ct_sp, ct_idir = ct_pack

    ct_slices   = np.zeros((n_raw, SLICE_SIZE, SLICE_SIZE), dtype=np.float32)
    mask_slices = np.zeros((n_raw, SLICE_SIZE, SLICE_SIZE), dtype=np.float32)

    print(f"\n  [PROCESS] Extracting {n_raw} orthogonal slices "
          f"({SLICE_SIZE}x{SLICE_SIZE} px, {SPACING_MM} mm/px, centerline step {step_mm:.2f} mm)")
    for i in range(n_raw):
        grid = build_perpendicular_grid(pts[i], tangents[i], SLICE_SIZE, SPACING_MM)
        ct_slices[i]   = _sample_prepped(ct_arr, ct_orig, ct_sp, ct_idir, grid,
                                         order=1, cval=-1024.0)
        # Linear interpolation of the binary mask, contoured later at 0.5: the boundary falls
        # between voxels instead of on voxel edges (nearest-neighbour gave ~1 mm diameter steps).
        mask_slices[i] = _sample_prepped(m_arr, m_orig, m_sp, m_idir, grid, order=1)
        if (i + 1) % 100 == 0:
            sys.stdout.write(f"\r    Processed: {i + 1} / {n_raw}")
            sys.stdout.flush()
    print("\n")

    skip_start, skip_end = SKIP_MM[name]
    v0, v1, ok = detect_valid_measurement_range(mask_slices, step_mm, skip_start, skip_end)
    if not ok:
        print(f"  [WARN] {REGION_NAMES[label]}: trimming failed (too short or empty slices); "
              "keeping all slices. Inspect this case.")
    print(f"  [AUTO-TRIM] {REGION_NAMES[label]} valid range: slice {v0} -> {v1} "
          f"({v1 - v0 + 1} slices, {(v1 - v0) * step_mm:.1f} mm)")

    sl = slice(v0, v1 + 1)
    np.savez_compressed(os.path.join(output_dir, f"slices_ct_{name}.npz"),      data=ct_slices[sl])
    np.savez_compressed(os.path.join(output_dir, f"slices_mask_{name}.npz"),    data=mask_slices[sl])
    np.savez_compressed(os.path.join(output_dir, f"labels_anatomy_{name}.npz"),
                        data=np.full(v1 - v0 + 1, label, dtype=int))
    np.savez_compressed(os.path.join(output_dir, f"centerline_pts_{name}.npz"), data=pts[sl])

    # Arc-length distance of every slice from the bifurcation (mm). The MPA centerline runs
    # valve -> bifurcation, the LPA/RPA centerlines run bifurcation -> distal.
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    dist_bif = (arc[-1] - arc) if name == "mpa" else arc
    np.savez_compressed(os.path.join(output_dir, f"centerline_dist_{name}.npz"),
                        data=dist_bif[sl])

    return {
        "n_raw_slices":  int(n_raw),
        "centerline_step_mm": round(step_mm, 3),
        "valid_start":   int(v0),
        "valid_end":     int(v1),
        "n_valid_slices": int(v1 - v0 + 1),
        "valid_length_mm": round((v1 - v0) * step_mm, 1),
        "trim_ok":       bool(ok),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. QA logging
# ══════════════════════════════════════════════════════════════════════════════
def write_case_qa(case_id: str, qa: dict, qa_dir: str, cohort_csv_path: str):
    os.makedirs(qa_dir, exist_ok=True)
    record = {"case_id": case_id,
              "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
              **qa}

    path = os.path.join(qa_dir, f"{case_id}_qa.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"  [QA] Per-case record written -> {path}")

    flat = {"case_id": case_id, "timestamp": record["timestamp"],
            "pa_voxels": qa["partition_voxels"]["total"],
            "mpa_valid_mm": qa["segments"]["mpa"]["valid_length_mm"],
            "lpa_valid_mm": qa["segments"]["lpa"]["valid_length_mm"],
            "rpa_valid_mm": qa["segments"]["rpa"]["valid_length_mm"],
            "all_trim_ok": all(s["trim_ok"] for s in qa["segments"].values()),
            "sides_unambiguous": qa.get("sides_unambiguous"),
            "possible_broken_branch": qa.get("possible_broken_branch"),
            "centerline_fallback": qa.get("centerline_fallback", "")}
    # Upsert: one row per case. Rewriting the file also keeps the header in sync if columns change.
    rows = []
    if os.path.isfile(cohort_csv_path):
        with open(cohort_csv_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("case_id") != case_id]
    rows.append({k: ("" if v is None else v) for k, v in flat.items()})
    rows.sort(key=lambda r: r["case_id"])
    with open(cohort_csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat.keys()), restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"  [QA] Cohort row updated -> {cohort_csv_path}")


def _save_runtime(script_name: str, elapsed: float, output_dir: str) -> None:
    path = os.path.join(output_dir, "pipeline_mode.json")
    try:
        data = {}
        if os.path.isfile(path):
            with open(path) as f:
                data = json.load(f)
        data[f"runtime_{script_name}_sec"] = round(elapsed, 2)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"  [WARN] Could not save runtime to pipeline_mode.json: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main(output_dir: str = None, case_id: str = None):
    t_start = time.perf_counter()

    output_dir = os.path.abspath(output_dir or os.getcwd())
    os.makedirs(output_dir, exist_ok=True)
    case_id = case_id or os.environ.get("CASE_ID") or os.path.basename(output_dir)

    ct_path = os.path.join(output_dir, "resampled_ct.nii.gz")
    pa_path = os.path.join(output_dir, "pa.nii.gz")
    vtp = {name: os.path.join(output_dir, f"centerline_{name}.vtp") for name in REGION}
    for p in [ct_path, pa_path]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required input not found: '{p}'")

    qa_dir          = os.path.join(output_dir, "qa_records")
    cohort_csv_path = os.path.join(os.path.dirname(output_dir), "cohort_qa.csv")

    print("\n" + "=" * 60)
    print(" STARTING PULMONARY ARTERY ORTHOGONAL CROSS-SECTION EXTRACTION")
    print("=" * 60)

    ct_img = sitk.ReadImage(ct_path)
    pa_img = sitk.ReadImage(pa_path)

    # 1. Partition the PA mask by nearest segment centerline
    print("\n  [PARTITION] Assigning PA voxels to MPA / LPA / RPA ...")
    branch_pts = {name: load_vtp_centerline(vtp[name])[0] for name in REGION}
    part_img   = partition_pa_mask(pa_img, branch_pts)
    sitk.WriteImage(part_img, os.path.join(output_dir, "pa_partition.nii.gz"))
    part_arr = sitk.GetArrayFromImage(part_img)
    partition_voxels = {REGION_NAMES[l].lower(): int((part_arr == l).sum()) for l in REGION.values()}
    partition_voxels["total"] = int((part_arr > 0).sum())

    # 2. Sample each segment (CT array is prepared once and reused)
    ct_pack = _prep_volume(ct_img)
    segments = {}
    for name in REGION:
        segments[name] = process_segment(name, vtp[name], ct_pack, part_img, output_dir)

    with open(os.path.join(output_dir, "cross_sections_meta.json"), "w") as f:
        json.dump({"spacing_mm": SPACING_MM, "slice_size": SLICE_SIZE}, f)
    print(f"\n  [META] Saved spacing_mm={SPACING_MM} to cross_sections_meta.json")

    # 3. QA (carry over flags written by steps 2 and 3)
    flags = {}
    mode_json = os.path.join(output_dir, "pipeline_mode.json")
    if os.path.isfile(mode_json):
        with open(mode_json) as f:
            m = json.load(f)
        flags = {"sides_unambiguous": m.get("centerline", {}).get("sides_unambiguous"),
                 "possible_broken_branch": m.get("possible_broken_branch"),
                 "centerline_fallback": ",".join(m.get("centerline", {}).get("fallback_used", []))}
    write_case_qa(case_id, {"partition_voxels": partition_voxels,
                            "segments": segments, **flags}, qa_dir, cohort_csv_path)

    elapsed = time.perf_counter() - t_start
    _save_runtime("cross_sections", elapsed, output_dir)
    print("=" * 60)
    print(f" PROCESS COMPLETED! Outputs saved to: {output_dir}")
    print(f" Total runtime: {elapsed:.2f} sec ({elapsed / 60:.2f} min)")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Pulmonary artery orthogonal cross-section extraction (MPA / LPA / RPA)."
    )
    parser.add_argument("--output-dir", required=True,
                        help="Per-case output directory (where all pipeline files live).")
    parser.add_argument("--case-id", default=None,
                        help="Case identifier for QA records (default: output folder name).")
    args = parser.parse_args()

    try:
        main(output_dir=args.output_dir, case_id=args.case_id)
    except (ValueError, FileNotFoundError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)