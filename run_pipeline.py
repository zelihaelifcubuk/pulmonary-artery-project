"""
run_pipeline.py  (pulmonary artery, local)
==========================================
Runs the full PA pipeline for the first NUM_CASES cases of dataset/.
Each step's output is streamed to the terminal and also saved to
outputs/<case>/pipeline_log.txt.

Expected layout (everything next to this file):
    run_pipeline.py, resampling.py, pa_extractor.py, centerline_extractor.py,
    cross_sections.py, diameter_measurement.py, generate_report.py
    dataset/
        meta.csv
        s0223/ ct.nii.gz, heartchambers_highres/, segmentations/
        s0310/ ...
    outputs/                  <- created automatically
        s0223/                <- one folder per case, same name as the dataset folder
        s0310/ ...

Usage:
    python run_pipeline.py                      # first NUM_CASES cases (set below)
    python run_pipeline.py --num-cases 3        # override NUM_CASES for this run
    python run_pipeline.py --case s0223         # one case only
    python run_pipeline.py --no-filter          # include cases marked bad in pa_mask_check.csv
    python run_pipeline.py --skip-done          # skip cases that already have a report.pdf
    python run_pipeline.py --case s0223 --start-step 4   # re-run from cross-sections onwards
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

# ── Settings ───────────────────────────────────────────────────────────────
NUM_CASES = 20          # how many cases to process: 10 = first 10, 102 = all of them

USE_MASK_CHECK = True   # if pa_mask_check.csv exists, only process cases marked OK in it

SCRIPTS_DIR        = os.path.dirname(os.path.abspath(__file__))
CHECK_CSV          = os.path.join(SCRIPTS_DIR, "pa_mask_check.csv")
DEFAULT_DATA_DIR   = os.path.join(SCRIPTS_DIR, "dataset")
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPTS_DIR, "outputs")

STEP_NAMES = {1: "resampling", 2: "pa_extractor", 3: "centerline_extractor",
              4: "cross_sections", 5: "diameter_measurement", 6: "generate_report"}

# Files that must exist after step 1 for the later steps to work.
STEP1_REQUIRED = ["resampled_ct.nii.gz", "resampled_pa.nii.gz", "resampled_rv.nii.gz",
                  "resampled_lung_left.nii.gz", "resampled_lung_right.nii.gz"]


def _script(name: str) -> str:
    return os.path.join(SCRIPTS_DIR, name)


def _run_step(cmd: list, label: str, log) -> bool:
    """Run a subprocess, stream every line to the terminal and the log file."""
    header = (f"\n{'─' * 60}\n  {label}\n  cmd: {' '.join(cmd)}\n{'─' * 60}\n")
    sys.stdout.write(header); sys.stdout.flush(); log.write(header)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line); sys.stdout.flush()
        log.write(line)
    proc.wait()
    log.flush()

    if proc.returncode != 0:
        msg = f"\n  [ERROR] {label} exited with code {proc.returncode}.\n"
        sys.stdout.write(msg); log.write(msg)
        return False
    return True


def _update_mode_json(out_dir: str, updates: dict) -> None:
    path = os.path.join(out_dir, "pipeline_mode.json")
    if not os.path.isfile(path):
        return
    with open(path) as f:
        data = json.load(f)
    data.update(updates)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def list_cases(data_dir: str) -> list:
    """Case folders = sub-folders of dataset/ that contain ct.nii.gz (meta.csv is ignored)."""
    return sorted(
        d for d in os.listdir(data_dir)
        if os.path.isfile(os.path.join(data_dir, d, "ct.nii.gz"))
    )


def filter_usable(cases: list):
    """Keep only cases with status OK in pa_mask_check.csv (cases not in the file are kept)."""
    if not (USE_MASK_CHECK and os.path.isfile(CHECK_CSV)):
        return cases, None
    with open(CHECK_CSV, newline="") as f:
        status = {r["case"]: r["status"] for r in csv.DictReader(f)}
    kept     = [c for c in cases if status.get(c, "OK") == "OK"]
    unlisted = [c for c in cases if c not in status]
    msg = (f"{len(kept)} of {len(cases)} cases are usable according to "
           f"{os.path.basename(CHECK_CSV)} ({len(cases) - len(kept)} excluded)")
    if unlisted:
        msg += f"; {len(unlisted)} not in the file were kept"
    return kept, msg


def run_case(case: str, data_dir: str, output_root: str, start_step: int = 1):
    """
    Run the pipeline for one case folder.
    Returns (ok, failed_step_number_or_None).
    start_step: 1=resampling, 2=pa_extractor, 3=centerline, 4=cross_sections,
                5=diameters, 6=report.
    """
    case_dir = os.path.join(data_dir, case)
    out_dir  = os.path.join(output_root, case)           # outputs/<case_name>/

    print(f"\n{'=' * 60}\n  CASE : {case}\n  OUT  : {out_dir}\n{'=' * 60}")

    if not os.path.isfile(os.path.join(case_dir, "ct.nii.gz")):
        print(f"  [SKIP] ct.nii.gz not found in {case_dir}")
        return False, 1
    pa_src = os.path.join(case_dir, "heartchambers_highres", "pulmonary_artery.nii.gz")
    if start_step == 1 and not os.path.isfile(pa_src):
        print(f"  [SKIP] pulmonary_artery mask not found: {pa_src}")
        return False, 1

    os.makedirs(out_dir, exist_ok=True)

    py = sys.executable        # same Python environment that launched this runner
    steps = [
        (1, "1/6  resampling.py",
         [py, _script("resampling.py"), case_dir, out_dir]),
        (2, "2/6  pa_extractor.py",
         [py, _script("pa_extractor.py"),
          os.path.join(out_dir, "resampled_pa.nii.gz"), "--output-dir", out_dir]),
        (3, "3/6  centerline_extractor.py",
         [py, _script("centerline_extractor.py"),
          os.path.join(out_dir, "pa.nii.gz"), "--output-dir", out_dir]),
        (4, "4/6  cross_sections.py",
         [py, _script("cross_sections.py"), "--output-dir", out_dir, "--case-id", case]),
        (5, "5/6  diameter_measurement.py",
         [py, _script("diameter_measurement.py"), "--output-dir", out_dir]),
        (6, "6/6  generate_report.py",
         [py, _script("generate_report.py"), "--output-dir", out_dir, "--case-id", case]),
    ]

    step_times = {}
    with open(os.path.join(out_dir, "pipeline_log.txt"), "a") as log:
        log.write(f"\n===== run {time.strftime('%Y-%m-%d %H:%M:%S')}  start-step={start_step} =====\n")

        for step_num, label, cmd in steps:
            if step_num < start_step:
                print(f"  [SKIP] {label}  (start-step={start_step})")
                continue

            t0 = time.time()
            ok = _run_step(cmd, label, log)
            step_times[step_num] = round(time.time() - t0, 1)
            if not ok:
                return False, step_num

            if step_num == 1:
                missing = [f for f in STEP1_REQUIRED
                           if not os.path.isfile(os.path.join(out_dir, f))]
                if missing:
                    msg = (f"\n  [ERROR] Step 1 finished but these files are missing: {missing}\n"
                           "          Check the mask file names in resampling.py (_HC_MASKS / "
                           "_LUNG_LOBES) against this case's folders.\n")
                    sys.stdout.write(msg); log.write(msg)
                    return False, 1

            # Step 2 (re)creates pipeline_mode.json -> record the runtimes of steps 1 and 2
            if step_num == 2:
                updates = {"runtime_extractor_sec": step_times[2]}
                if 1 in step_times:
                    updates["runtime_resampling_sec"] = step_times[1]
                _update_mode_json(out_dir, updates)

            # Steps 3-5 write their own runtimes; add the total before the report reads the JSON
            elif step_num == 5:
                path = os.path.join(out_dir, "pipeline_mode.json")
                if os.path.isfile(path):
                    with open(path) as f:
                        data = json.load(f)
                    total = round(sum(data.get(f"runtime_{k}_sec", 0.0) for k in
                                      ("resampling", "extractor", "centerline",
                                       "cross_sections", "diameter")), 1)
                    _update_mode_json(out_dir, {"runtime_total_pipeline_sec": total})

    return True, None


def main():
    parser = argparse.ArgumentParser(description="Pulmonary artery pipeline (local).")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help=f"Dataset folder (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help=f"Folder that will hold one sub-folder per case "
                             f"(default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--num-cases", type=int, default=None,
                        help=f"How many cases to process (default: NUM_CASES = {NUM_CASES}).")
    parser.add_argument("--case", default=None,
                        help="Process only this case folder name, e.g. s0223.")
    parser.add_argument("--no-filter", action="store_true",
                        help="Ignore pa_mask_check.csv and use every case.")
    parser.add_argument("--skip-done", action="store_true",
                        help="Skip cases whose outputs/<case>/report.pdf already exists.")
    parser.add_argument("--start-step", type=int, default=1, choices=range(1, 7),
                        metavar="{1..6}",
                        help="Skip steps before this one: 1=resampling, 2=pa_extractor, "
                             "3=centerline, 4=cross_sections, 5=diameters, 6=report.")
    args = parser.parse_args()

    data_dir    = os.path.abspath(args.data_dir)
    output_root = os.path.abspath(args.output_dir)
    if not os.path.isdir(data_dir):
        print(f"[ERROR] Dataset folder not found: {data_dir}")
        sys.exit(1)
    os.makedirs(output_root, exist_ok=True)

    all_cases = list_cases(data_dir)
    if args.case:
        if args.case not in all_cases:
            print(f"[ERROR] Case '{args.case}' not found (needs {args.case}/ct.nii.gz in {data_dir}).")
            sys.exit(1)
        cases = [args.case]
    else:
        n = args.num_cases if args.num_cases is not None else NUM_CASES
        pool, note = (all_cases, None) if args.no_filter else filter_usable(all_cases)
        if note:
            print(note)
        cases = pool[:n]
    print(f"Found {len(all_cases)} case(s) in {data_dir}. Processing {len(cases)}.")

    results, t_batch = {}, time.time()
    for i, case in enumerate(cases, start=1):
        print(f"\n[{i}/{len(cases)}]")
        if args.skip_done and os.path.isfile(os.path.join(output_root, case, "report.pdf")):
            print(f"  [SKIP] {case}: report.pdf already exists")
            results[case] = ("skipped", None)
            continue
        t0 = time.time()
        ok, failed_step = run_case(case, data_dir, output_root, start_step=args.start_step)
        results[case] = ("ok" if ok else "failed", failed_step, round(time.time() - t0, 1))

    print(f"\n{'=' * 60}\n  BATCH SUMMARY\n{'=' * 60}")
    for case, res in results.items():
        status = res[0]
        if status == "ok":
            print(f"  [OK     ] {case}  ({res[2]:.0f} s)")
        elif status == "skipped":
            print(f"  [SKIPPED] {case}")
        else:
            print(f"  [FAILED ] {case}  (step {res[1]}: {STEP_NAMES.get(res[1], '?')})")
    n_failed = sum(1 for r in results.values() if r[0] == "failed")
    print(f"{'=' * 60}")
    print(f"  {len(results) - n_failed} ok/skipped, {n_failed} failed, "
          f"total {time.time() - t_batch:.0f} s")
    print(f"  Outputs: {output_root}")
    print(f"{'=' * 60}")
    sys.exit(n_failed)


if __name__ == "__main__":
    main()