"""
generate_report.py  (pulmonary artery version)
==============================================
Generates a per-case PDF report summarising all pipeline steps.

Called as the final step in run_pipeline.py. Reads the files that are
already on disk and writes a single report.pdf.

Report pages
────────────
  1. Title & Pipeline Overview
  2. CT & Mask Resampling   — axial/coronal/sagittal views through the PA, with PA / aorta / RV overlay
  3. PA Mask Extraction     — 3-D rendering of pa.nii.gz (2 views) + cleaning QC
  4. Centerline Extraction  — MPA / LPA / RPA tubes over the semi-transparent partitioned PA surface
  5. Cross-Section Panels   — maximum-diameter slice for each of MPA, LPA, RPA
  6. Diameter Measurement   — profile plot + per-segment summary table
  7. Landmark Diameters     — landmark cross-sections, ascending aorta, PA:Ao, contrast class,
                              comparison with published reference values (no diagnosis)
  8. Bifurcation Level       — literature-standard MPA landmark: axial caliper at the level of
                              the PA bifurcation, aorta on the same slice, and the perpendicular
                              measurement at the same position

Dependencies: matplotlib, numpy, pandas, SimpleITK, vtk, scikit-image
"""

from __future__ import annotations

import json
import logging
import math
import os
import textwrap
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import pandas as pd
import SimpleITK as sitk

try:
    import vtk
    from vtk.util import numpy_support
    _HAS_VTK = True
except ImportError:
    _HAS_VTK = False
    print("[WARN] vtk not found — 3-D renders will be skipped.")

try:
    from skimage.measure import find_contours
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Colour / style constants
# ─────────────────────────────────────────────────────────────────────────────
DARK_BG   = "#ffffff"
PANEL_BG  = "#eaeef2"
GRID_COL  = "#c8d0d8"
TEXT_COL  = "#0d1117"
MUTED_COL = "#57606a"
ACCENT    = "#1f6feb"

# One colour per segment (MPA, LPA, RPA); the remaining entries are spare
REGION_COLORS = ["#e8194b", "#f0a500", "#3cb44b", "#0082c8", "#9b59b6", "#ff7518"]

# Diameter overlay colours — distinct from all region colours and the cyan contour
MAX_DIAM_COLOR  = "#ff00ff"   # magenta — max (longest) diameter line + label
PERP_DIAM_COLOR = "#ffff00"   # yellow  — perpendicular diameter line + label

# ─────────────────────────────────────────────────────────────────────────────
# 3-D rendering config  (matches instructor's renderings_3d.py schema)
# ─────────────────────────────────────────────────────────────────────────────
_BASE_CFG = {
    "smoothing_factor":  0.5,
    "decimation_factor": 0.0,
    "render_size":       860,
}

# pa.nii.gz: one label (value 1)
_CFG_PA = {**_BASE_CFG, "labels": {
    1: {"color": [0.85, 0.15, 0.15], "opacity": 0.90, "visible": True},
}}

# pa_partition.nii.gz: 1 = MPA, 2 = LPA, 3 = RPA
_CFG_PART = {**_BASE_CFG, "labels": {
    1: {"color": [0.85, 0.15, 0.15], "opacity": 0.90, "visible": True},   # MPA
    2: {"color": [0.15, 0.70, 0.20], "opacity": 0.90, "visible": True},   # LPA
    3: {"color": [0.10, 0.30, 0.90], "opacity": 0.90, "visible": True},   # RPA
}}


# ─────────────────────────────────────────────────────────────────────────────
# Embedded 3-D rendering helpers
# (extracted from instructor's renderings_3d.py — ai_engine dependency removed)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_smoothing_params(smoothing_factor: float):
    pass_band      = 10.0 ** (-4.0 * smoothing_factor)
    num_iterations = int(20 + smoothing_factor * 40)
    return pass_band, num_iterations


def _sitk_to_vtk(sitk_image):
    
    arr_view  = sitk.GetArrayViewFromImage(sitk_image)
    spacing   = sitk_image.GetSpacing()
    origin    = sitk_image.GetOrigin()
    direction = sitk_image.GetDirection()

    vtk_arr = numpy_support.numpy_to_vtk(arr_view.ravel(), deep=False)
    vtk_arr.SetNumberOfComponents(1)

    dims = arr_view.shape[::-1]        # ZYX → XYZ
    vtk_img = vtk.vtkImageData()
    vtk_img.SetDimensions(dims)
    vtk_img.SetSpacing(1, 1, 1)
    vtk_img.SetOrigin(0, 0, 0)
    vtk_img.GetPointData().SetScalars(vtk_arr)

    lps_to_ras = [-1.0, -1.0, 1.0]
    mat = vtk.vtkMatrix4x4()
    for i in range(3):
        for j in range(3):
            mat.SetElement(i, j, lps_to_ras[i] * direction[i * 3 + j] * spacing[j])
        mat.SetElement(i, 3, lps_to_ras[i] * origin[i])
    mat.SetElement(3, 3, 1.0)

    transform = vtk.vtkTransform()
    transform.SetMatrix(mat)
    return vtk_img, transform


def _create_label_surface(vtk_img, label_value, transform,
                           pass_band, num_iterations, decimation_factor):
    fe = vtk.vtkDiscreteFlyingEdges3D()
    fe.SetInputData(vtk_img)
    fe.SetValue(0, label_value)
    fe.ComputeGradientsOff()
    fe.ComputeNormalsOff()
    fe.Update()
    if fe.GetOutput().GetNumberOfPolys() == 0:
        return None
    result = fe.GetOutput()

    if decimation_factor > 0.0:
        dec = vtk.vtkDecimatePro()
        dec.SetInputData(result)
        dec.SetFeatureAngle(60)
        dec.SplittingOff()
        dec.PreserveTopologyOn()
        dec.SetMaximumError(1)
        dec.SetTargetReduction(decimation_factor)
        dec.Update()
        result = dec.GetOutput()

    if num_iterations > 0 and pass_band < 1.0:
        sm = vtk.vtkWindowedSincPolyDataFilter()
        sm.SetInputData(result)
        sm.SetNumberOfIterations(num_iterations)
        sm.SetPassBand(pass_band)
        sm.BoundarySmoothingOff()
        sm.FeatureEdgeSmoothingOff()
        sm.NonManifoldSmoothingOn()
        sm.NormalizeCoordinatesOn()
        sm.Update()
        result = sm.GetOutput()

    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputData(result)
    tf.SetTransform(transform)

    nm = vtk.vtkPolyDataNormals()
    nm.SetInputConnection(tf.GetOutputPort())
    nm.ConsistencyOn()
    nm.SplittingOff()
    nm.Update()
    return nm.GetOutput()


def _make_renderer():
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.92, 0.92, 0.92)
    renderer.SetGradientBackground(False)
    renderer.RemoveAllLights()
    light = vtk.vtkLight()
    light.SetLightTypeToHeadlight()
    light.SetIntensity(1.0)
    renderer.AddLight(light)
    return renderer


def _aim_camera(renderer, view_direction: str, zoom_factor: float = 1.3):
    bounds = [0.0] * 6
    renderer.ComputeVisiblePropBounds(bounds)
    cx = (bounds[0] + bounds[1]) / 2
    cy = (bounds[2] + bounds[3]) / 2
    cz = (bounds[4] + bounds[5]) / 2
    dx, dy, dz = bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4]
    fov = math.radians(30.0)

    if view_direction == "coronal":
        dist = max(dx, dz) / (2.0 * math.tan(fov / 2.0)) * zoom_factor
        pos, up = (cx, cy + dist, cz), (0, 0, 1)
    elif view_direction == "sagittal":
        dist = max(dy, dz) / (2.0 * math.tan(fov / 2.0)) * zoom_factor
        pos, up = (cx - dist, cy, cz), (0, 0, 1)
    else:                                    # axial
        dist = max(dx, dy) / (2.0 * math.tan(fov / 2.0)) * zoom_factor
        pos, up = (cx, cy, cz + dist), (0, 1, 0)

    cam = renderer.GetActiveCamera()
    cam.ParallelProjectionOff()
    cam.SetViewAngle(30.0)
    cam.SetPosition(*pos)
    cam.SetViewUp(*up)
    cam.SetFocalPoint(cx, cy, cz)
    renderer.ResetCameraClippingRange()


def _renderer_to_array(renderer, size: int) -> np.ndarray:
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(size, size)
    rw.AddRenderer(renderer)
    rw.Render()

    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()
    w2i.Update()

    img  = w2i.GetOutput()
    dims = img.GetDimensions()
    arr  = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars())
    return np.flipud(arr.reshape(dims[1], dims[0], 3))


def _pad_vtk_image(vtk_img):
    """Pad by 1 voxel on all sides (Slicer convention for marching cubes)."""
    ext = vtk_img.GetExtent()
    pad = vtk.vtkImageConstantPad()
    pad.SetInputData(vtk_img)
    pad.SetOutputWholeExtent(ext[0]-1, ext[1]+1, ext[2]-1,
                              ext[3]+1, ext[4]-1, ext[5]+1)
    pad.Update()
    out = pad.GetOutput()
    out.SetOrigin(0, 0, 0)
    out.SetSpacing(1, 1, 1)
    return out


def _render_mask_to_array(sitk_image, view_direction: str,
                           cfg: dict,
                           opacity_override: float = None) -> Optional[np.ndarray]:
    
    if not _HAS_VTK:
        return None

    vtk_img, transform = _sitk_to_vtk(sitk_image)
    vtk_img = _pad_vtk_image(vtk_img)

    pb, ni    = _compute_smoothing_params(cfg.get("smoothing_factor", 0.5))
    dec_fac   = cfg.get("decimation_factor", 0.0)
    renderer  = _make_renderer()
    any_actor = False

    for lbl, lcfg in cfg["labels"].items():
        if not lcfg.get("visible", True):
            continue
        surface = _create_label_surface(vtk_img, lbl, transform, pb, ni, dec_fac)
        if surface is None:
            continue
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*lcfg["color"])
        actor.GetProperty().SetOpacity(
            opacity_override if opacity_override is not None
            else lcfg.get("opacity", 1.0)
        )
        actor.GetProperty().SetInterpolationToPhong()
        actor.GetProperty().SetAmbient(0.20)
        actor.GetProperty().SetDiffuse(0.70)
        actor.GetProperty().SetSpecular(0.20)
        renderer.AddActor(actor)
        any_actor = True

    if not any_actor:
        return None

    _aim_camera(renderer, view_direction)
    return _renderer_to_array(renderer, cfg.get("render_size", 860))


def _render_centerlines_to_array(sitk_image, vtp_paths: dict,
                                  view_direction: str,
                                  cfg: dict) -> Optional[np.ndarray]:
    
    if not _HAS_VTK:
        return None

    vtk_img, transform = _sitk_to_vtk(sitk_image)
    vtk_img = _pad_vtk_image(vtk_img)

    pb, ni   = _compute_smoothing_params(cfg.get("smoothing_factor", 0.5))
    dec_fac  = cfg.get("decimation_factor", 0.0)
    renderer = _make_renderer()
    any_actor = False

    # ── Semi-transparent vessel surface ──────────────────────────────────────
    for lbl, lcfg in cfg["labels"].items():
        if not lcfg.get("visible", True):
            continue
        surface = _create_label_surface(vtk_img, lbl, transform, pb, ni, dec_fac)
        if surface is None:
            continue
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surface)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*lcfg["color"])
        actor.GetProperty().SetOpacity(0.18)
        actor.GetProperty().SetInterpolationToPhong()
        renderer.AddActor(actor)
        any_actor = True

    # ── LPS→RAS transform for VTP polylines ──────────────────────────────────

    lps_ras_mat = vtk.vtkMatrix4x4()
    lps_ras_mat.Identity()
    lps_ras_mat.SetElement(0, 0, -1.0)
    lps_ras_mat.SetElement(1, 1, -1.0)
    lps_ras_tf = vtk.vtkTransform()
    lps_ras_tf.SetMatrix(lps_ras_mat)

    tube_colors = {
        "mpa": [1.00, 0.90, 0.10],   # yellow
        "lpa": [0.20, 0.95, 0.30],   # bright green
        "rpa": [0.20, 0.55, 1.00],   # bright blue
    }

    for key, path in vtp_paths.items():
        if not path or not os.path.isfile(path):
            continue
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(path)
        reader.Update()

        lps_filter = vtk.vtkTransformPolyDataFilter()
        lps_filter.SetInputData(reader.GetOutput())
        lps_filter.SetTransform(lps_ras_tf)
        lps_filter.Update()

        tube = vtk.vtkTubeFilter()
        tube.SetInputConnection(lps_filter.GetOutputPort())
        tube.SetRadius(1.5)
        tube.SetNumberOfSides(14)
        tube.Update()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(tube.GetOutputPort())
        mapper.ScalarVisibilityOff()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*tube_colors.get(key, [1, 1, 1]))
        actor.GetProperty().SetOpacity(1.0)
        actor.GetProperty().SetInterpolationToPhong()
        actor.GetProperty().SetAmbient(0.25)
        actor.GetProperty().SetDiffuse(0.75)
        renderer.AddActor(actor)
        any_actor = True

    if not any_actor:
        return None

    _aim_camera(renderer, view_direction, zoom_factor=1.35)
    return _renderer_to_array(renderer, cfg.get("render_size", 860))


# ─────────────────────────────────────────────────────────────────────────────
# Layout / drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dark_fig(w: float, h: float) -> plt.Figure:
    return plt.figure(figsize=(w, h), facecolor=DARK_BG)


def _page_header(fig: plt.Figure, text: str, y: float = 0.965) -> None:
    fig.text(0.5, y, text, ha="center", va="top", fontsize=14,
             color=ACCENT, fontweight="bold")
    ax = fig.add_axes([0.05, y - 0.038, 0.90, 0.002], facecolor=GRID_COL)
    ax.axis("off")


def _img_ax(fig, rect, img_rgb, title, title_color=TEXT_COL):
    ax = fig.add_axes(rect, facecolor="black")
    if img_rgb is not None:
        ax.imshow(img_rgb, aspect="equal")
    else:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                color=MUTED_COL, fontsize=11, transform=ax.transAxes)
    ax.set_title(title, color=title_color, fontsize=9, pad=3)
    ax.axis("off")
    return ax


def _load_npz(directory: str, name: str) -> Optional[np.ndarray]:
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        return None
    return np.load(path)["data"]


def _ct_window(arr: np.ndarray, wl: float = 40, ww: float = 400) -> np.ndarray:
    lo, hi = wl - ww / 2, wl + ww / 2
    return np.clip((arr.astype(float) - lo) / (hi - lo), 0.0, 1.0)


def _endpoints_from_row(row):
    """(row, col) end points of the longest (A-B) and perpendicular (C-D) diameters written by
    diameter_measurement.py; None if the CSV has no end-point columns."""
    try:
        v = {k: float(row[k]) for k in ("A_x_px", "A_y_px", "B_x_px", "B_y_px",
                                         "C_x_px", "C_y_px", "D_x_px", "D_y_px")}
    except (KeyError, TypeError, ValueError):
        return None
    if any(np.isnan(x) for x in v.values()):
        return None
    return ((v["A_y_px"], v["A_x_px"]), (v["B_y_px"], v["B_x_px"]),
            (v["C_y_px"], v["C_x_px"]), (v["D_y_px"], v["D_x_px"]))


def _compute_diameter_endpoints(mask_sl: np.ndarray):
    
    if not _HAS_SKIMAGE:
        return None

    contours = find_contours((mask_sl > 0.5).astype(float), 0.5)
    if not contours:
        return None

    boundary = max(contours, key=len)       # shape (N, 2), format (row, col)

    step = max(1, len(boundary) // 300)
    pts  = boundary[::step]                 # (M, 2)

    if len(pts) < 4:
        return None

    diff     = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]   # (M, M, 2)
    sq_dists = (diff ** 2).sum(axis=-1)                         # (M, M)
    idx      = np.unravel_index(sq_dists.argmax(), sq_dists.shape)
    p1, p2   = pts[idx[0]], pts[idx[1]]                         # each (row, col)

    mid       = (p1 + p2) / 2.0
    direction = p2 - p1
    norm      = np.linalg.norm(direction)
    if norm < 1e-6:
        return (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), None, None

    perp  = np.array([-direction[1], direction[0]]) / norm   # unit perp in (row, col)
    projs = (pts - mid) @ perp
    q1    = mid + projs.min() * perp
    q2    = mid + projs.max() * perp

    return (
        (float(p1[0]), float(p1[1])),
        (float(p2[0]), float(p2[1])),
        (float(q1[0]), float(q1[1])),
        (float(q2[0]), float(q2[1])),
    )



# ─────────────────────────────────────────────────────────────────────────────
# Page 1 — Title & Pipeline Overview
# ─────────────────────────────────────────────────────────────────────────────

def _make_title_page(pdf: PdfPages, case_id: str, mode_data: dict,
                     script_dir: str) -> None:
    fig = _dark_fig(11, 8.5)

    fig.text(0.5, 0.925, "Pulmonary Artery Diameter Measurement Pipeline",
             ha="center", fontsize=21, color=ACCENT, fontweight="bold")
    fig.text(0.5, 0.872, f"Case: {case_id}",
             ha="center", fontsize=15, color=TEXT_COL)

    vol = mode_data.get("pa_volume_ml")
    cl  = mode_data.get("centerline", {})
    fig.text(0.5, 0.838,
             f"PA volume: {vol if vol is not None else 'N/A'} mL   |   "
             f"Possible broken branch: {mode_data.get('possible_broken_branch', 'N/A')}   |   "
             f"Left/right unambiguous: {cl.get('sides_unambiguous', 'N/A')}",
             ha="center", fontsize=10, color=MUTED_COL)

    # ── Runtimes ──────────────────────────────────────────────────────────────
    rt_keys = [
        ("runtime_resampling_sec",     "1 · Resampling"),
        ("runtime_extractor_sec",      "2 · PA Extraction"),
        ("runtime_centerline_sec",     "3 · Centerline Extraction"),
        ("runtime_cross_sections_sec", "4 · Cross-Sections"),
        ("runtime_diameter_sec",       "5 · Diameter Measurement"),
    ]
    rt_lines = [
        (f"{label}:  {mode_data[k]:.1f} s  ({mode_data[k]/60:.1f} min)", False)
        for k, label in rt_keys if k in mode_data
    ]
    total_sec = mode_data.get("runtime_total_pipeline_sec")
    if total_sec is not None:
        rt_lines.append(
            (f"Total (steps 1–5):  {total_sec:.1f} s  ({total_sec/60:.1f} min)", True)
        )
    if rt_lines:
        fig.text(0.5, 0.805, "Step Runtimes",
                 ha="center", fontsize=10, color=ACCENT, fontweight="bold")
        for i, (line, is_total) in enumerate(rt_lines):
            fig.text(0.5, 0.778 - i * 0.026, line,
                     ha="center", fontsize=9.0,
                     color=ACCENT if is_total else TEXT_COL,
                     fontweight="bold" if is_total else "normal")

    # ── Pipeline table ────────────────────────────────────────────────────────
    steps = [
        ("1", "Resampling",
         "ct.nii.gz + pulmonary_artery, aorta, heart_ventricle_right "
         "(heartchambers_highres) + lung lobes (segmentations)",
         "resampled_ct, resampled_pa, resampled_aorta, resampled_rv, "
         "resampled_lung_left/right (.nii.gz)",
         "CT: linear; masks: nearest-neighbour onto the resampled CT grid "
         "(1×1×1 mm isotropic)"),
        ("2", "PA Extraction",
         "resampled_pa.nii.gz",
         "pa.nii.gz, pipeline_mode.json",
         "Largest component, hole filling; auxiliary-mask checks"),
        ("3", "Centerline",
         "pa.nii.gz + resampled_rv + resampled_lung_left/right",
         "centerline_mpa.vtp, centerline_lpa.vtp, centerline_rpa.vtp",
         "Skeleton Y endpoints (MPA end nearest RV; left/right by lung "
         "centroids); vmtk + bifurcation split"),
        ("4", "Cross-Sections",
         "centerline VTPs + resampled_ct.nii.gz + pa.nii.gz",
         "pa_partition.nii.gz, slices_ct/mask/labels/pts_*.npz (12 files), meta JSON",
         "Nearest-centerline MPA/LPA/RPA partition; perpendicular slice "
         "stacks; end-trimming"),
        ("5", "Diameter Measurement",
         "slices_mask_*.npz + cross_sections_meta.json",
         "pa_diameters.csv",
         "Longest + perpendicular diameter, area; world coords per slice"),
        ("6", "Report (this file)",
         "all above",
         "report.pdf",
         "Auto-generated; no manual steps"),
    ]

    col_x   = [0.02, 0.07, 0.22, 0.50, 0.75]
    headers = ["#", "Step", "Input", "Output", "Method"]

    ax = fig.add_axes([0.03, 0.03, 0.94, 0.43], facecolor=PANEL_BG)
    ax.axis("off")

    hy = 0.970
    for cx, hdr in zip(col_x, headers):
        ax.text(cx, hy, hdr, va="top", fontsize=8.0,
                color=ACCENT, fontweight="bold", transform=ax.transAxes)
    ax.plot([0, 1], [0.900, 0.900], color=GRID_COL, lw=0.8,
            transform=ax.transAxes, clip_on=False)
    _COL_WRAP = [None, None, 42, 44, 44]

    row_y = 0.845
    for num, name, inp, out, method in steps:
        raw     = [num, name, inp, out, method]
        wrapped = [
            textwrap.fill(v, w, break_on_hyphens=False) if w is not None else v
            for v, w in zip(raw, _COL_WRAP)
        ]
        n_lines  = max(v.count('\n') + 1 for v in wrapped)
        row_step = 0.030 + 0.040 * n_lines

        for cx, val in zip(col_x, wrapped):
            ax.text(cx, row_y, val, va="top", clip_on=True,
                    fontsize=7.0, linespacing=1.3,
                    color=TEXT_COL if cx < 0.22 else MUTED_COL,
                    transform=ax.transAxes)
        row_y -= row_step

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Page 2 — CT & Mask Resampling
# ─────────────────────────────────────────────────────────────────────────────

def _make_resampling_page(pdf: PdfPages, script_dir: str) -> None:
    fig = _dark_fig(11, 8.5)
    _page_header(fig, "Step 1 · CT & Mask Resampling")

    ct_path = os.path.join(script_dir, "resampled_ct.nii.gz")
    if not os.path.isfile(ct_path):
        fig.text(0.5, 0.5, "resampled_ct.nii.gz not found",
                 ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    ct_img = sitk.ReadImage(ct_path)
    ct_arr = sitk.GetArrayFromImage(ct_img)          # ZYX
    sz, sy, sx = ct_arr.shape

    def _load_mask(name: str) -> Optional[np.ndarray]:
        p = os.path.join(script_dir, name)
        if not os.path.isfile(p):
            return None
        resamp = sitk.ResampleImageFilter()
        resamp.SetReferenceImage(ct_img)
        resamp.SetInterpolator(sitk.sitkNearestNeighbor)
        resamp.SetDefaultPixelValue(0)
        return sitk.GetArrayFromImage(resamp.Execute(sitk.ReadImage(p))) > 0

    pa_m = _load_mask("resampled_pa.nii.gz")
    ao_m = _load_mask("resampled_aorta.nii.gz")
    rv_m = _load_mask("resampled_rv.nii.gz")
    print(f"[REPORT] Masks found: PA={pa_m is not None}, aorta={ao_m is not None}, "
          f"RV={rv_m is not None}")

    # Slice through the centre of the PA so every view actually shows it
    if pa_m is not None and pa_m.any():
        cz, cy, cx = (int(round(v)) for v in np.argwhere(pa_m).mean(axis=0))
    else:
        cz, cy, cx = sz // 2, sy // 2, sx // 2

    # Coronal/sagittal: put superior at the top when index increases toward superior
    z_up   = ct_img.GetDirection()[8] > 0
    origin = "lower" if z_up else "upper"

    overlay_specs = [(rv_m, [0.10, 0.85, 0.10, 0.60]),     # RV  (green)
                     (ao_m, [0.10, 0.25, 1.00, 0.70]),     # aorta (blue)
                     (pa_m, [1.00, 0.10, 0.10, 0.85])]     # PA  (red, on top)

    def _slice_of(arr, view):
        if arr is None:
            return None
        return {"ax": arr[cz, :, :], "cor": arr[:, cy, :], "sag": arr[:, :, cx]}[view]

    view_specs = [
        (f"Axial   (z = {cz})",   "ax",  "upper"),
        (f"Coronal (y = {cy})",   "cor", origin),
        (f"Sagittal (x = {cx})",  "sag", origin),
    ]
    for i, (title, view, org) in enumerate(view_specs):
        ax = fig.add_axes([0.04 + i * 0.325, 0.28, 0.29, 0.58], facecolor="black")
        ax.imshow(_ct_window(_slice_of(ct_arr, view)), cmap="gray",
                  aspect="equal", origin=org)
        overlay = np.zeros((*_slice_of(ct_arr, view).shape, 4))
        for m, rgba in overlay_specs:
            sl = _slice_of(m, view)
            if sl is not None:
                overlay[sl] = rgba
        ax.imshow(overlay, aspect="equal", origin=org)
        ax.set_title(title, color=TEXT_COL, fontsize=9, pad=3)
        ax.axis("off")

    sp  = ct_img.GetSpacing()
    sz_ = ct_img.GetSize()
    meta = [
        f"Resampled size:     {sz_[0]} × {sz_[1]} × {sz_[2]} voxels",
        f"Resampled spacing:  {sp[0]:.2f} × {sp[1]:.2f} × {sp[2]:.2f} mm  (isotropic)",
        f"Physical extent:    {sz_[0]*sp[0]:.0f} × {sz_[1]*sp[1]:.0f} × {sz_[2]*sp[2]:.0f} mm",
    ]
    ax_m = fig.add_axes([0.04, 0.09, 0.57, 0.15], facecolor=PANEL_BG)
    ax_m.axis("off")
    for j, line in enumerate(meta):
        ax_m.text(0.02, 0.86 - j * 0.30, line, color=TEXT_COL,
                  fontsize=9.5, va="top", transform=ax_m.transAxes)

    handles = [
        mpatches.Patch(color=[1.00, 0.12, 0.12], label="Pulmonary artery"),
        mpatches.Patch(color=[0.12, 0.28, 1.00], label="Aorta"),
        mpatches.Patch(color=[0.12, 0.85, 0.12], label="Right ventricle"),
    ]
    ax_l = fig.add_axes([0.64, 0.09, 0.32, 0.15], facecolor=PANEL_BG)
    ax_l.axis("off")
    leg = ax_l.legend(handles=handles, loc="center", frameon=False, fontsize=10)
    plt.setp(leg.get_texts(), color=TEXT_COL)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Page 3 — PA Mask Extraction
# ─────────────────────────────────────────────────────────────────────────────

def _make_extractor_page(pdf: PdfPages, script_dir: str, mode_data: dict) -> None:
    fig = _dark_fig(11, 8.5)
    _page_header(fig, "Step 2 · PA Mask Extraction  (pa_extractor.py)")

    mask_path = os.path.join(script_dir, "pa.nii.gz")
    if not os.path.isfile(mask_path) or not _HAS_VTK:
        reason = "pa.nii.gz not found" if not os.path.isfile(mask_path) else "vtk unavailable"
        fig.text(0.5, 0.5, reason, ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    sitk_img = sitk.ReadImage(mask_path)
    img_cor = _render_mask_to_array(sitk_img, "coronal",  _CFG_PA)
    img_sag = _render_mask_to_array(sitk_img, "sagittal", _CFG_PA)

    _img_ax(fig, [0.02, 0.12, 0.46, 0.76], img_cor, "Anterior View")
    _img_ax(fig, [0.52, 0.12, 0.46, 0.76], img_sag, "Lateral View")

    handles = [mpatches.Patch(color=[0.85, 0.15, 0.15], label="Pulmonary artery (cleaned)")]
    ax_l = fig.add_axes([0.18, 0.005, 0.64, 0.075], facecolor=DARK_BG)
    ax_l.axis("off")
    leg = ax_l.legend(handles=handles, loc="center", frameon=False, fontsize=10)
    plt.setp(leg.get_texts(), color=TEXT_COL)

    fig.text(0.5, 0.100,
             f"PA volume: {mode_data.get('pa_volume_ml', 'N/A')} mL   |   "
             f"components found: {mode_data.get('components_found', 'N/A')}   |   "
             f"holes filled: {mode_data.get('holes_filled_voxels', 'N/A')} voxels",
             ha="center", fontsize=9, color=MUTED_COL)

    aux = mode_data.get("aux_masks", {})
    aux_txt = "   |   ".join(
        f"{name}: {'OK' if info.get('present') and info.get('same_grid', True) else 'CHECK'}"
        for name, info in aux.items()
    )
    broken = mode_data.get("possible_broken_branch", False)
    fig.text(0.5, 0.082,
             ("WARNING: a large component was dropped (possible disconnected branch).   "
              if broken else "") + (f"Auxiliary masks  {aux_txt}" if aux_txt else ""),
             ha="center", fontsize=8,
             color="#c0392b" if broken else MUTED_COL)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Page 4 — Centerline Extraction
# ─────────────────────────────────────────────────────────────────────────────

def _make_centerline_page(pdf: PdfPages, script_dir: str, mode_data: dict) -> None:
    fig = _dark_fig(11, 8.5)
    _page_header(fig, "Step 3 · Centerline Extraction  (centerline_extractor.py)")

    part_path = os.path.join(script_dir, "pa_partition.nii.gz")
    pa_path   = os.path.join(script_dir, "pa.nii.gz")
    if os.path.isfile(part_path):
        mask_path, cfg = part_path, _CFG_PART
    else:
        mask_path, cfg = pa_path, _CFG_PA

    all_vtp = {
        "mpa": os.path.join(script_dir, "centerline_mpa.vtp"),
        "lpa": os.path.join(script_dir, "centerline_lpa.vtp"),
        "rpa": os.path.join(script_dir, "centerline_rpa.vtp"),
    }
    vtp_paths = {k: v for k, v in all_vtp.items() if os.path.isfile(v)}

    if not os.path.isfile(mask_path) or not _HAS_VTK:
        reason = "PA mask not found" if not os.path.isfile(mask_path) else "vtk unavailable"
        fig.text(0.5, 0.5, reason, ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    sitk_img = sitk.ReadImage(mask_path)
    img_cor = _render_centerlines_to_array(sitk_img, vtp_paths, "coronal",  cfg)
    img_sag = _render_centerlines_to_array(sitk_img, vtp_paths, "sagittal", cfg)

    _img_ax(fig, [0.02, 0.12, 0.46, 0.76], img_cor, "Anterior View")
    _img_ax(fig, [0.52, 0.12, 0.46, 0.76], img_sag, "Lateral View")

    tube_colors = {
        "mpa": ([1.00, 0.90, 0.10], "Main PA (MPA)"),
        "lpa": ([0.20, 0.95, 0.30], "Left PA (LPA)"),
        "rpa": ([0.20, 0.55, 1.00], "Right PA (RPA)"),
    }
    handles = [mpatches.Patch(color=col, label=lbl) for col, lbl in tube_colors.values()]
    handles.append(mpatches.Patch(color=[0.55, 0.55, 0.55], alpha=0.3,
                                  label="Vessel surface (semi-transparent)"))
    ax_l = fig.add_axes([0.12, 0.005, 0.76, 0.075], facecolor=DARK_BG)
    ax_l.axis("off")
    leg = ax_l.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=10)
    plt.setp(leg.get_texts(), color=TEXT_COL)

    # Point-count stats
    stats = []
    for key, (col, lbl) in tube_colors.items():
        path = vtp_paths.get(key)
        if path:
            rd = vtk.vtkXMLPolyDataReader()
            rd.SetFileName(path)
            rd.Update()
            n = rd.GetOutput().GetNumberOfPoints()
            stats.append(f"{lbl}: {n} pts (~{n * 0.5:.0f} mm)")
    if stats:
        fig.text(0.5, 0.100, "  |  ".join(stats),
                 ha="center", fontsize=8.5, color=MUTED_COL)

    cl = mode_data.get("centerline", {})
    if cl:
        bif = cl.get("bifurcation_point_mm")
        fig.text(0.5, 0.082,
                 f"Bifurcation (mm): {bif}   |   MPA end → RV: {cl.get('mpa_end_to_rv_mm')} mm"
                 f"   |   Left/right unambiguous: {cl.get('sides_unambiguous')}"
                 f"   |   Skeleton fallback: {', '.join(cl.get('fallback_used', [])).upper() or 'none'}",
                 ha="center", fontsize=8,
                 color=MUTED_COL if (cl.get("sides_unambiguous", True)
                                     and not cl.get("fallback_used")) else "#c0392b")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Page 5 — Cross-Section Extraction  (per-segment max panels)
# ─────────────────────────────────────────────────────────────────────────────

_VESSELS = [("MPA", "mpa"), ("LPA", "lpa"), ("RPA", "rpa")]


def _make_crosssections_page(pdf: PdfPages, script_dir: str,
                              df: pd.DataFrame) -> None:
    fig = _dark_fig(11, 8.5)
    _page_header(fig, "Step 4 · Cross-Section Extraction — Segment Maximum Diameters")

    stacks: dict[str, tuple] = {}
    for vessel, stem in _VESSELS:
        ct_   = _load_npz(script_dir, f"slices_ct_{stem}.npz")
        mask_ = _load_npz(script_dir, f"slices_mask_{stem}.npz")
        if ct_ is not None and mask_ is not None:
            stacks[vessel] = (ct_, mask_)

    if not stacks:
        fig.text(0.5, 0.5, "Cross-section NPZ stacks not found",
                 ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    if df.empty:
        fig.text(0.5, 0.5, "No diameter CSV data found",
                 ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    df_num = df.copy()
    for col in ("Longest_Diameter_mm", "Area_mm2", "Equivalent_Diameter_mm"):
        if col in df_num.columns:
            df_num[col] = pd.to_numeric(df_num[col], errors="coerce")

    p_w, p_h, p_y = 0.29, 0.55, 0.30
    xs = [0.04 + c * (p_w + 0.025) for c in range(3)]

    for idx, (vessel, _) in enumerate(_VESSELS):
        color = REGION_COLORS[idx % len(REGION_COLORS)]
        ax = fig.add_axes([xs[idx], p_y, p_w, p_h], facecolor="black")

        vdf = df_num[df_num["Vessel"] == vessel]
        region = vdf["Anatomical_Region"].iloc[0] if not vdf.empty else vessel

        if vessel not in stacks:
            ax.set_title(region, color=color, fontsize=8, fontweight="bold", pad=2)
            ax.text(0.5, 0.5, "No stack", ha="center", va="center",
                    color=MUTED_COL, transform=ax.transAxes)
            ax.axis("off")
            continue

        sub = vdf.dropna(subset=["Longest_Diameter_mm"])
        if sub.empty:
            ax.set_title(region, color=color, fontsize=8, fontweight="bold", pad=2)
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    color=MUTED_COL, transform=ax.transAxes)
            ax.axis("off")
            continue

        best   = sub.loc[sub["Longest_Diameter_mm"].idxmax()]
        sl_idx = min(int(best["Slice_Index"]), len(stacks[vessel][0]) - 1)
        ct_sl, mask_sl = stacks[vessel][0][sl_idx], stacks[vessel][1][sl_idx]

        ax.imshow(_ct_window(ct_sl), cmap="gray", aspect="equal", origin="upper")

        if _HAS_SKIMAGE:
            for c in find_contours((mask_sl > 0.5).astype(float), 0.5):
                ax.plot(c[:, 1], c[:, 0], color="#00e5ff", linewidth=0.9, zorder=3)

            ep = _endpoints_from_row(best)        # the points step 5 actually measured
            if ep is None:                         # older CSV without end-point columns
                ep = _compute_diameter_endpoints(mask_sl)
            if ep is not None:
                (r1, c1), (r2, c2), perp_ep1, perp_ep2 = ep
                ax.plot([c1, c2], [r1, r2], color=MAX_DIAM_COLOR, linewidth=1.5, zorder=4)
                if perp_ep1 is not None:
                    ax.plot([perp_ep1[1], perp_ep2[1]], [perp_ep1[0], perp_ep2[0]],
                            color=PERP_DIAM_COLOR, linewidth=1.5, zorder=4)

        diam   = float(best["Longest_Diameter_mm"])
        perp_v = best.get("Perpendicular_Diameter_mm", "")

        ax.set_title(f"{region}  ·  Slice {sl_idx}",
                     color=color, fontsize=7.5, fontweight="bold", pad=2)
        ax.text(0.03, 0.97, f"Max: {diam:.1f} mm",
                ha="left", va="top", color=MAX_DIAM_COLOR,
                fontsize=7.0, fontweight="bold", transform=ax.transAxes)
        if perp_v != "" and not pd.isna(perp_v):
            ax.text(0.03, 0.89, f"Perp: {float(perp_v):.1f} mm",
                    ha="left", va="top", color=PERP_DIAM_COLOR,
                    fontsize=7.0, fontweight="bold", transform=ax.transAxes)
        area, eqd = best.get("Area_mm2", np.nan), best.get("Equivalent_Diameter_mm", np.nan)
        if not pd.isna(area) and not pd.isna(eqd):
            ax.text(0.03, 0.81, f"Area: {float(area):.0f} mm²  (eq. Ø {float(eqd):.1f} mm)",
                    ha="left", va="top", color="#ffffff",
                    fontsize=6.5, transform=ax.transAxes)

        ax.axis("off")

    ax_leg = fig.add_axes([0.15, 0.001, 0.70, 0.028], facecolor=DARK_BG)
    ax_leg.axis("off")
    leg_handles = [
        mpatches.Patch(color="#00e5ff",       label="Vessel contour"),
        mpatches.Patch(color=MAX_DIAM_COLOR,  label="Max diameter"),
        mpatches.Patch(color=PERP_DIAM_COLOR, label="Perpendicular diameter"),
    ]
    leg = ax_leg.legend(handles=leg_handles, loc="center", ncol=3,
                        frameon=False, fontsize=7.5)
    plt.setp(leg.get_texts(), color=TEXT_COL)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Page 6 — Diameter Profile + Segment Summary Table
# ─────────────────────────────────────────────────────────────────────────────

def _make_diameter_page(pdf: PdfPages, df: pd.DataFrame) -> None:
    fig = _dark_fig(11, 8.5)
    _page_header(fig, "Step 5 · Diameter Measurement  (pa_diameters.csv)")

    if df.empty:
        fig.text(0.5, 0.5, "No CSV data found",
                 ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    df_num = df.copy()
    df_num["Longest_Diameter_mm"] = pd.to_numeric(
        df_num["Longest_Diameter_mm"], errors="coerce"
    )

    # ── Profile plot ──────────────────────────────────────────────────────────
    ax_p = fig.add_axes([0.08, 0.54, 0.88, 0.36], facecolor="#f7f7f7")   # leaves a gap above the table

    x_offset    = 0
    color_idx   = 0
    region_meta = []          # [{region, vessel, best, best_perp, color}]
    boundaries  = []          # (x_start, x_end, label) per segment

    for vessel, _ in _VESSELS:
        vdf = (df_num[df_num["Vessel"] == vessel]
               .dropna(subset=["Longest_Diameter_mm"]))
        if vdf.empty:
            continue
        for region in vdf["Anatomical_Region"].drop_duplicates():
            rdf = vdf[vdf["Anatomical_Region"] == region]
            col = REGION_COLORS[color_idx % len(REGION_COLORS)]
            ax_p.scatter(rdf["Slice_Index"].values + x_offset,
                         rdf["Longest_Diameter_mm"].values,
                         s=2.5, color=col, alpha=0.55, zorder=3)
            best = rdf.loc[rdf["Longest_Diameter_mm"].idxmax()]
            bx   = int(best["Slice_Index"]) + x_offset
            by   = float(best["Longest_Diameter_mm"])
            ax_p.scatter([bx], [by], s=55, color=col, zorder=5,
                         edgecolors="white", linewidths=0.5)
            ax_p.text(bx, by + 0.4, f"{by:.1f}",
                      color=col, fontsize=6.5, ha="center", va="bottom", zorder=6)
            best_perp     = best      # perpendicular diameter on the SAME slice as the maximum
            region_meta.append({"region": region, "vessel": vessel,
                                "best": best, "best_perp": best_perp, "color": col})
            boundaries.append((x_offset, x_offset + int(vdf["Slice_Index"].max()), vessel))
            color_idx += 1
        x_offset += int(vdf["Slice_Index"].max()) + 30

    for x0, x1, name in boundaries:
        ax_p.text((x0 + x1) / 2, 1.0, name, transform=ax_p.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=7.5, color=MUTED_COL)

    ax_p.set_xlabel("Slice Index (proximal → distal within each segment)",
                    color="#1a1a1a", fontsize=9)
    ax_p.set_ylabel("Longest diameter (mm)", color="#1a1a1a", fontsize=9)
    ax_p.tick_params(colors="#1a1a1a", labelsize=8)
    for spine in ax_p.spines.values():
        spine.set_color("#aaaaaa")
    ax_p.yaxis.grid(True, color="#cccccc", lw=0.6, alpha=0.9)
    ax_p.set_axisbelow(True)
    leg = ax_p.legend(
        handles=[mpatches.Patch(color=m["color"], label=m["region"]) for m in region_meta],
        loc="upper right", ncol=1, frameon=False, fontsize=7
    )
    plt.setp(leg.get_texts(), color="#1a1a1a")

    # ── Summary table ─────────────────────────────────────────────────────────
    col_hdrs = ["Region", "Vessel", "Sl",
                "Max (mm)", "Max X", "Max Y", "Max Z",
                "Perp (mm)", "Perp X", "Perp Y", "Perp Z"]
    col_x    = [0.00, 0.19, 0.26, 0.32, 0.42, 0.51, 0.60, 0.69, 0.78, 0.87, 0.95]

    ax_t = fig.add_axes([0.04, 0.02, 0.93, 0.37], facecolor=PANEL_BG)
    ax_t.axis("off")

    for cx, hdr in zip(col_x, col_hdrs):
        ax_t.text(cx, 0.970, hdr, va="top", fontsize=6.5,
                  color=ACCENT, fontweight="bold", transform=ax_t.transAxes)
    ax_t.plot([0, 1], [0.895, 0.895], color=GRID_COL, lw=0.8,
              transform=ax_t.transAxes, clip_on=False)

    def _fmt(v):
        if v is None or v == "" or (isinstance(v, float) and pd.isna(v)):
            return "—"
        try:
            return f"{float(v):.2f}"
        except (ValueError, TypeError):
            return str(v)

    row_y    = 0.835
    row_step = min(0.12, 0.82 / max(len(region_meta), 1))
    for m in region_meta:
        b      = m["best"]
        b_perp = m["best_perp"]
        vals = [
            m["region"],
            m["vessel"],
            str(int(b["Slice_Index"])),
            _fmt(b.get("Longest_Diameter_mm")),
            _fmt(b.get("World_X_mm")),
            _fmt(b.get("World_Y_mm")),
            _fmt(b.get("World_Z_mm")),
            _fmt(b_perp.get("Perpendicular_Diameter_mm")),
            _fmt(b_perp.get("Perp_World_X_mm")),
            _fmt(b_perp.get("Perp_World_Y_mm")),
            _fmt(b_perp.get("Perp_World_Z_mm")),
        ]
        for j, (cx, val) in enumerate(zip(col_x, vals)):
            ax_t.text(cx, row_y, val, va="top", fontsize=6.5, clip_on=True,
                      color=m["color"] if j == 0 else TEXT_COL,
                      transform=ax_t.transAxes)
        row_y -= row_step
        if row_y < 0.02:
            break

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Page 7 — Landmark measurements, ascending aorta and PA:Ao ratio
# ─────────────────────────────────────────────────────────────────────────────

# Published CT reference values (shown for orientation only; the pipeline gives no diagnosis).
# 29 mm: Truong et al. 2012 (Framingham, men); PA:Ao > 1: common CT sign (e.g. Ratanawatkul et al. 2020).
REF_MPA_MM = 29.0
REF_PA_AO  = 1.0


def _num(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


_LBL_BOX = dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.5)


def _landmark_panel(fig, rect, vessel, color, lm, stacks, df_num, title=None):
    """Cross-section at the centre of the landmark window, with the lines measured on it."""
    ax = fig.add_axes(rect, facecolor="black")
    ax.set_title(title or (f"{vessel} landmark\n{lm.get('landmark_mm_from_bifurcation', 15):g} mm "
                 f"{'proximal' if vessel == 'MPA' else 'distal'} to the bifurcation"),
                 color=color, fontsize=7.5, fontweight="bold", pad=3)
    ax.axis("off")
    k = lm.get("centre_slice_index")
    if vessel not in stacks or k is None:
        ax.text(0.5, 0.5, "No landmark slice", ha="center", va="center",
                color=MUTED_COL, transform=ax.transAxes, bbox=_LBL_BOX)
        return
    ct_, mask_ = stacks[vessel]
    k = int(min(max(k, 0), len(ct_) - 1))
    ax.imshow(_ct_window(ct_[k]), cmap="gray", aspect="equal", origin="upper")
    if _HAS_SKIMAGE:
        for c in find_contours((mask_[k] > 0.5).astype(float), 0.5):
            ax.plot(c[:, 1], c[:, 0], color="#00e5ff", linewidth=0.9, zorder=3)
    row = df_num[(df_num["Vessel"] == vessel) & (df_num["Slice_Index"] == k)]
    ep = _endpoints_from_row(row.iloc[0]) if not row.empty else None
    if ep is not None:
        (r1, c1), (r2, c2), p1, p2 = ep
        ax.plot([c1, c2], [r1, r2], color=MAX_DIAM_COLOR, linewidth=1.3, zorder=4)
        ax.plot([p1[1], p2[1]], [p1[0], p2[0]], color=PERP_DIAM_COLOR, linewidth=1.3, zorder=4)
    if lm.get("ok"):
        ax.text(0.03, 0.97, f"Eq. Ø {lm['equivalent_mm']:.1f} mm", ha="left", va="top",
                color="#ffffff", fontsize=7.5, fontweight="bold", transform=ax.transAxes, bbox=_LBL_BOX)
        ax.text(0.03, 0.89, f"Longest {lm['longest_mm']:.1f} mm", ha="left", va="top",
                color=MAX_DIAM_COLOR, fontsize=7, transform=ax.transAxes, bbox=_LBL_BOX)
        ax.text(0.03, 0.82, f"Perp. {lm['perpendicular_mm']:.1f} mm", ha="left", va="top",
                color=PERP_DIAM_COLOR, fontsize=7, transform=ax.transAxes, bbox=_LBL_BOX)
        ax.text(0.03, 0.04, "median over the 5 mm window", ha="left", va="bottom",
                color="#bbbbbb", fontsize=6, transform=ax.transAxes, bbox=_LBL_BOX)
    else:
        ax.text(0.5, 0.06, "NOT REPORTED", ha="center", va="bottom", color="#ff5555",
                fontsize=9, fontweight="bold", transform=ax.transAxes, bbox=_LBL_BOX)


def _aorta_panel(fig, rect, script_dir, ao, mpa_lm):
    """Axial CT through the MPA landmark with the PA and aorta outlines (radiological view)."""
    ax = fig.add_axes(rect, facecolor="black")
    ax.axis("off")
    k = ao.get("axial_slice")
    ct_path = os.path.join(script_dir, "resampled_ct.nii.gz")
    if k is None or not os.path.isfile(ct_path):
        ax.set_title("Axial slice through the MPA landmark", color=TEXT_COL, fontsize=7.5, pad=2)
        ax.text(0.5, 0.5, ao.get("note", "Aorta not measured"), ha="center", va="center",
                color=MUTED_COL, fontsize=8, wrap=True, transform=ax.transAxes)
        return
    img = sitk.ReadImage(ct_path)
    ct  = sitk.GetArrayFromImage(img)[int(k)]
    def _slice(name):
        f = os.path.join(script_dir, name)
        return sitk.GetArrayFromImage(sitk.ReadImage(f))[int(k)] > 0 if os.path.isfile(f) else None
    pa, aorta = _slice("pa.nii.gz"), _slice("resampled_aorta.nii.gz")

    # radiological display: patient's right on the image left, anterior on top
    d = np.array(img.GetDirection()).reshape(3, 3)
    fx, fy = d[0, 0] < 0, d[1, 1] < 0
    def _flip(a):
        if a is None:
            return None
        return a[::-1 if fy else 1, ::-1 if fx else 1]
    def _to_disp(pt):
        i, j, _ = img.TransformPhysicalPointToContinuousIndex([float(c) for c in pt])
        ny, nx = ct.shape
        return (nx - 1 - i if fx else i), (ny - 1 - j if fy else j)

    ax.imshow(_ct_window(_flip(ct)), cmap="gray", aspect="equal", origin="upper")
    if _HAS_SKIMAGE:
        for m, col in ((_flip(pa), "#e8194b"), (_flip(aorta), "#f0a500")):
            if m is not None and m.any():
                for c in find_contours(m.astype(float), 0.5):
                    ax.plot(c[:, 1], c[:, 0], color=col, linewidth=0.9)
    pts = []
    if mpa_lm.get("point_mm"):
        x, y = _to_disp(mpa_lm["point_mm"]); pts.append((x, y))
        ax.plot(x, y, "+", color="#00e5ff", markersize=9, mew=1.6)
    if ao.get("centroid_mm"):
        x, y = _to_disp(ao["centroid_mm"]); pts.append((x, y))
        ax.text(x, y, "Ao", color="#f0a500", fontsize=8, fontweight="bold",
                ha="center", va="center")
    if pts:                                      # zoom on the two vessels
        cx, cy = np.mean(pts, axis=0)
        half = 60.0 / img.GetSpacing()[0]
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy + half, cy - half)
    ax.set_title(f"Ascending aorta\naxial slice {k} through the MPA landmark (+)",
                 color=TEXT_COL, fontsize=7.5, fontweight="bold", pad=3)
    ax.text(0.02, 0.02, "R", color="#ffffff", fontsize=8, transform=ax.transAxes)
    ax.text(0.92, 0.02, "L", color="#ffffff", fontsize=8, transform=ax.transAxes)


def _make_landmark_page(pdf: PdfPages, script_dir: str, mode_data: dict,
                        df: pd.DataFrame) -> None:
    fig = _dark_fig(11, 8.5)
    _page_header(fig, "Step 5 · Landmark Diameters and PA:Ao Ratio  (values compared with references)")
    summ = mode_data.get("diameter_summary", {})
    if not summ or df.empty:
        fig.text(0.5, 0.5, "No landmark data in pipeline_mode.json (re-run diameter_measurement.py)",
                 ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    df_num = df.copy()
    df_num["Slice_Index"] = pd.to_numeric(df_num["Slice_Index"], errors="coerce")
    stacks = {}
    for vessel, stem in _VESSELS:
        ct_   = _load_npz(script_dir, f"slices_ct_{stem}.npz")
        mask_ = _load_npz(script_dir, f"slices_mask_{stem}.npz")
        if ct_ is not None and mask_ is not None:
            stacks[vessel] = (ct_, mask_)

    # ── top row: the three landmark cross-sections ──────────────────────────
    p_w, p_h, p_y = 0.215, 0.36, 0.53
    for idx, (vessel, _) in enumerate(_VESSELS):
        lm = summ.get(vessel, {}).get("landmark", {})
        _landmark_panel(fig, [0.03 + idx * 0.235, p_y, p_w, p_h], vessel,
                        REGION_COLORS[idx], lm, stacks, df_num)
    ao     = summ.get("ascending_aorta", {})
    mpa_lm = summ.get("MPA", {}).get("landmark", {})
    _aorta_panel(fig, [0.735, p_y, 0.235, p_h], script_dir, ao, mpa_lm)

    # ── table ────────────────────────────────────────────────────────────────
    ax_t = fig.add_axes([0.04, 0.04, 0.92, 0.44]); ax_t.axis("off")
    f = lambda v, nd=1: "—" if _num(v) is None else f"{float(v):.{nd}f}"
    cols  = ["Segment", "Eq. Ø (mm)", "Longest (mm)", "Perp. (mm)",
             "Valid / window", "Segment max (mm)", "Note"]
    col_x = [0.0, 0.11, 0.21, 0.31, 0.40, 0.50, 0.62]
    y = 0.97
    for cx, c in zip(col_x, cols):
        ax_t.text(cx, y, c, fontsize=7.5, fontweight="bold", color=TEXT_COL, va="top",
                  transform=ax_t.transAxes)
    y -= 0.075
    for idx, (vessel, _) in enumerate(_VESSELS):
        seg = summ.get(vessel, {}); lm = seg.get("landmark", {}); ok = lm.get("ok")
        note = lm.get("note", "") if not ok else ("; ".join(seg.get("flags", [])) or "")
        vals = [vessel,
                f(lm.get("equivalent_mm")) if ok else "—",
                f(lm.get("longest_mm")) if ok else "—",
                f(lm.get("perpendicular_mm")) if ok else "—",
                f"{lm.get('valid_slices', '—')} / {lm.get('window_slices', '—')}",
                f(seg.get("max_diameter_mm")),
                textwrap.fill(textwrap.shorten(note, 130, placeholder="…"), 62) if note else ("not reported" if not ok else "")]
        for j, (cx, v) in enumerate(zip(col_x, vals)):
            ax_t.text(cx, y, v, va="top", transform=ax_t.transAxes,
                      fontsize=6.5 if j == 6 else 7.5,
                      color=REGION_COLORS[idx] if j == 0 else ("#c0392b" if j == 6 else TEXT_COL),
                      fontweight="bold" if j in (0, 1) else "normal")
        y -= 0.07

    con = summ.get("contrast", {})
    pa_ao = ao.get("pa_ao_ratio") if ao.get("ok") else None
    mpa_eq = mpa_lm.get("equivalent_mm") if mpa_lm.get("ok") else None
    def _vs(v, ref, inclusive):
        if _num(v) is None:
            return "not available"
        above = float(v) >= ref if inclusive else float(v) > ref
        return ("at or above" if inclusive else "above") + " the reference value" if above \
            else "below the reference value"
    lines = [
        ("Ascending aorta (eq. Ø, axial)", f"{f(ao.get('equivalent_mm'))} mm" if ao.get("ok")
            else f"not measured ({ao.get('note', '')})"),
        ("PA:Ao ratio (MPA eq. Ø / aorta eq. Ø)", f(pa_ao, 2)),
        ("Contrast class (PA core HU)", f"{con.get('class', '—')}  ({f(con.get('pa_core_hu'), 0)} HU)"),
        (f"MPA eq. Ø vs. reference ≥ {REF_MPA_MM:g} mm", _vs(mpa_eq, REF_MPA_MM, True)),
        (f"PA:Ao vs. reference > {REF_PA_AO:g}", _vs(pa_ao, REF_PA_AO, False)),
    ]
    y -= 0.03
    for lab, val in lines:
        ax_t.text(0.0, y, lab, fontsize=7.5, color=MUTED_COL, va="top", transform=ax_t.transAxes)
        ax_t.text(0.31, y, val, fontsize=7.5, color=TEXT_COL, fontweight="bold", va="top",
                  transform=ax_t.transAxes)
        y -= 0.065

    notes = ("Landmark = median over a 5 mm window centred 15 mm from the bifurcation along the "
             "centerline; the image shows the centre slice and the lines measured on it. The "
             "equivalent diameter is the primary measure. A landmark is not reported if fewer than "
             "60% of the window slices are valid, trimming failed, or the branch is flagged. "
             "Reference values are published CT thresholds (MPA ≥ 29 mm, PA:Ao > 1) and are shown "
             "for orientation only: this report gives no diagnosis, and the values have not been "
             "validated against human readers. In contrast scans the mask follows the lumen; in "
             "non-contrast scans it follows the outer wall (about 3 mm larger).")
    ax_t.text(0.0, max(y - 0.01, 0.0), textwrap.fill(notes, 175), fontsize=6.5, color=MUTED_COL,
              va="top", transform=ax_t.transAxes)

    ax_leg = fig.add_axes([0.10, 0.475, 0.80, 0.03]); ax_leg.axis("off")
    leg = ax_leg.legend(handles=[
        mpatches.Patch(color="#00e5ff", label="Vessel contour"),
        mpatches.Patch(color=MAX_DIAM_COLOR, label="Longest diameter"),
        mpatches.Patch(color=PERP_DIAM_COLOR, label="Perpendicular diameter"),
        mpatches.Patch(color="#e8194b", label="PA mask (axial)"),
        mpatches.Patch(color="#f0a500", label="Aorta mask (axial)")],
        loc="center", ncol=5, frameon=False, fontsize=7)
    plt.setp(leg.get_texts(), color=TEXT_COL)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Page 8 — Literature-standard landmark: axial level of the PA bifurcation
# ─────────────────────────────────────────────────────────────────────────────

def _bif_axial_panel(fig, rect, script_dir, bl):
    """Axial slice at the bifurcation level: PA outline, caliper across the trunk, aorta."""
    ax = fig.add_axes(rect, facecolor="black"); ax.axis("off")
    k = bl.get("axial_slice"); a = bl.get("axial", {})
    ct_path = os.path.join(script_dir, "resampled_ct.nii.gz")
    if k is None or not os.path.isfile(ct_path):
        ax.text(0.5, 0.5, "No axial slice", ha="center", va="center", color=MUTED_COL,
                transform=ax.transAxes)
        return
    img = sitk.ReadImage(ct_path); k = int(k)
    ct = sitk.GetArrayFromImage(img)[k]
    def _sl(name):
        f = os.path.join(script_dir, name)
        return sitk.GetArrayFromImage(sitk.ReadImage(f))[k] > 0 if os.path.isfile(f) else None
    pa, aorta = _sl("pa.nii.gz"), _sl("resampled_aorta.nii.gz")
    d = np.array(img.GetDirection()).reshape(3, 3); fx, fy = d[0, 0] < 0, d[1, 1] < 0
    flip = lambda m: None if m is None else m[::-1 if fy else 1, ::-1 if fx else 1]
    ny, nx = ct.shape
    def disp(pt):
        i, j, _ = img.TransformPhysicalPointToContinuousIndex([float(c) for c in pt])
        return (nx - 1 - i if fx else i), (ny - 1 - j if fy else j)
    ax.imshow(_ct_window(flip(ct)), cmap="gray", aspect="equal", origin="upper")
    if _HAS_SKIMAGE:
        for m, col in ((flip(pa), "#e8194b"), (flip(aorta), "#f0a500")):
            if m is not None and m.any():
                for c in find_contours(m.astype(float), 0.5):
                    ax.plot(c[:, 1], c[:, 0], color=col, linewidth=0.9)
    ends = a.get("caliper_ends_mm")
    if ends:
        (x1, y1), (x2, y2) = disp(ends[0]), disp(ends[1])
        ax.plot([x1, x2], [y1, y2], color=MAX_DIAM_COLOR, linewidth=1.8)
        ax.text(x2, y2, f" {a['mpa_diameter_mm']:.1f} mm", color=MAX_DIAM_COLOR, fontsize=8,
                fontweight="bold", va="center", bbox=_LBL_BOX)
    ao = a.get("aorta", {})
    if ao.get("centroid_mm"):
        x, y = disp(ao["centroid_mm"])
        ax.text(x, y, f"Ao\n{ao['min_width_mm']:.1f} mm", color="#f0a500", fontsize=7.5,
                fontweight="bold", ha="center", va="center", bbox=_LBL_BOX)
    c0 = a.get("mpa_centroid_mm")
    if c0:
        cx, cy = disp(c0); half = 55.0 / img.GetSpacing()[0]
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy + half, cy - half)
    ax.set_title(f"Axial slice {k} at the level of the PA bifurcation\n"
                 "MPA caliper perpendicular to the trunk axis (magenta)",
                 color=TEXT_COL, fontsize=8, fontweight="bold", pad=3)
    ax.text(0.02, 0.02, "R", color="#ffffff", fontsize=8, transform=ax.transAxes)
    ax.text(0.94, 0.02, "L", color="#ffffff", fontsize=8, transform=ax.transAxes)


def _make_bifurcation_level_page(pdf: PdfPages, script_dir: str, mode_data: dict,
                                 df: pd.DataFrame) -> None:
    fig = _dark_fig(11, 8.5)
    _page_header(fig, "Step 5 · MPA at the Level of the PA Bifurcation  (literature-standard landmark)")
    bl = mode_data.get("diameter_summary", {}).get("bifurcation_level", {})
    if not bl or df.empty:
        fig.text(0.5, 0.5, "No bifurcation-level data in pipeline_mode.json "
                 "(re-run diameter_measurement.py)", ha="center", color="red", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return
    if not bl.get("ok"):
        fig.text(0.5, 0.5, f"Bifurcation-level landmark not measured: {bl.get('note', '')}",
                 ha="center", color="red", fontsize=11)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig); return

    _bif_axial_panel(fig, [0.04, 0.42, 0.44, 0.48], script_dir, bl)

    df_num = df.copy()
    df_num["Slice_Index"] = pd.to_numeric(df_num["Slice_Index"], errors="coerce")
    stacks = {}
    ct_ = _load_npz(script_dir, "slices_ct_mpa.npz"); mk_ = _load_npz(script_dir, "slices_mask_mpa.npz")
    if ct_ is not None and mk_ is not None:
        stacks["MPA"] = (ct_, mk_)
    pp = bl.get("perpendicular", {})
    _landmark_panel(fig, [0.56, 0.45, 0.38, 0.42], "MPA", REGION_COLORS[0], pp, stacks, df_num,
                    title=f"Same position, perpendicular to the centerline\n"
                          f"{pp.get('landmark_mm_from_bifurcation', 0):.1f} mm proximal to the bifurcation")

    a = bl.get("axial", {}); ao = a.get("aorta", {})
    f = lambda v, nd=1: "—" if _num(v) is None else f"{float(v):.{nd}f}"
    ax_t = fig.add_axes([0.04, 0.03, 0.92, 0.36]); ax_t.axis("off")
    rows = [
        ("Axial (as in the reference studies)", ""),
        ("   MPA diameter perpendicular to the trunk axis", f"{f(a.get('mpa_diameter_mm'))} mm"),
        ("   Ascending aorta, same slice (minimum width)", f"{f(ao.get('min_width_mm'))} mm"
            if ao.get("ok") else f"not measured ({ao.get('note', '')})"),
        ("   PA:Ao (axial)", f(a.get("pa_ao_ratio"), 2)),
        ("Perpendicular to the centerline (pipeline method)", ""),
        ("   MPA equivalent / longest / perpendicular diameter",
            (f"{f(pp.get('equivalent_mm'))} / {f(pp.get('longest_mm'))} / {f(pp.get('perpendicular_mm'))} mm"
             if pp.get("ok") else f"not reported ({pp.get('note', '')})")),
        ("   PA:Ao (MPA equivalent / aorta equivalent)", f(pp.get("pa_ao_ratio"), 2)),
    ]
    y = 0.97
    for lab, val in rows:
        bold = val == ""
        ax_t.text(0.0, y, lab, fontsize=8, va="top", transform=ax_t.transAxes,
                  color=TEXT_COL if bold else MUTED_COL, fontweight="bold" if bold else "normal")
        ax_t.text(0.42, y, val, fontsize=8, va="top", color=TEXT_COL, fontweight="bold",
                  transform=ax_t.transAxes)
        y -= 0.085
    notes = ("Landmark definition from the CT reference literature: the main PA and the ascending aorta "
             "are measured on the axial slice at the level of the PA bifurcation (Truong et al. 2012, "
             "Framingham, non-contrast: 90th percentile 28.9 mm men / 26.9 mm women, PA:Ao 0.9; "
             "Lee et al. 2015, non-contrast: widest diameter perpendicular to the long axis of the MPA, "
             "31.3 mm men / 29.6 mm women). With contrast, normal values are higher (Berger et al. 2022, "
             "CT angiography: mean 32.0 mm). Values are shown for "
             "orientation only; no diagnosis is made. The perpendicular value is the median over 5 mm "
             "around the MPA centerline point nearest to the centre of the axial MPA section.")
    ax_t.text(0.0, max(y - 0.02, 0.0), textwrap.fill(notes, 175), fontsize=6.5, color=MUTED_COL,
              va="top", transform=ax_t.transAxes)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(script_dir: str = None, case_id: str = None) -> str:
    if script_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    if case_id is None:
        case_id = os.environ.get("CASE_ID", os.path.basename(script_dir))

    report_path = os.path.join(script_dir, "report.pdf")

    mode_json_path = os.path.join(script_dir, "pipeline_mode.json")
    mode_data: dict = {}
    if os.path.isfile(mode_json_path):
        with open(mode_json_path) as f:
            mode_data = json.load(f)
    else:
        print("[REPORT] pipeline_mode.json not found — title page will lack QA info.")

    df = pd.DataFrame()
    csv_path = os.path.join(script_dir, "pa_diameters.csv")
    if os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)

    print(f"\n[REPORT] Generating report.pdf — case '{case_id}'")
    print(f"[REPORT] CSV rows : {len(df)}")

    with PdfPages(report_path) as pdf:
        print("[REPORT]  1/8  Title & overview")
        _make_title_page(pdf, case_id, mode_data, script_dir)

        print("[REPORT]  2/8  CT & Mask Resampling")
        _make_resampling_page(pdf, script_dir)

        print("[REPORT]  3/8  PA Mask Extraction  (3-D render)")
        _make_extractor_page(pdf, script_dir, mode_data)

        print("[REPORT]  4/8  Centerline Extraction  (3-D render)")
        _make_centerline_page(pdf, script_dir, mode_data)

        print("[REPORT]  5/8  Cross-Section Panels")
        _make_crosssections_page(pdf, script_dir, df)

        print("[REPORT]  6/8  Diameter Profile & Summary Table")
        _make_diameter_page(pdf, df)

        print("[REPORT]  7/8  Landmark Diameters & PA:Ao")
        _make_landmark_page(pdf, script_dir, mode_data, df)

        print("[REPORT]  8/8  MPA at the Bifurcation Level (literature landmark)")
        _make_bifurcation_level_page(pdf, script_dir, mode_data, df)

    print(f"[REPORT] Saved → {report_path}")
    return report_path


if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser(
        description="Generate a per-case PDF report from the pulmonary artery pipeline outputs."
    )
    _parser.add_argument("--output-dir", default=None,
                         help="Per-case output directory (where pipeline outputs live). "
                              "Defaults to the script's own directory.")
    _parser.add_argument("--case-id", default=None,
                         help="Case label shown on the title page. "
                              "Defaults to the output directory's folder name.")
    _args = _parser.parse_args()
    generate_report(script_dir=_args.output_dir, case_id=_args.case_id)