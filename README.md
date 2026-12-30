# Pulmonary Artery Segmentation and Diameter Measurement from CT

An automated pipeline that measures the pulmonary artery (PA) on chest CT. It starts from a CT scan and its segmentation masks, extracts the centerlines of the main (MPA), left (LPA) and right (RPA) pulmonary arteries, measures diameters perpendicular to the centerline, and writes a PDF report for each case.

This is a master's student project. The aim is a reproducible **measurement method**. It is not a diagnostic tool, and the measurements have not yet been compared with a clinical reader.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `resampling.py` | Resamples the CT to 1 mm isotropic voxels and puts all masks on the same grid |
| 2 | `pa_extractor.py` | Cleans the PA mask: largest connected component, internal holes filled |
| 3 | `centerline_extractor.py` | Finds the PA bifurcation and extracts MPA, LPA and RPA centerlines with VMTK |
| 4 | `cross_sections.py` | Samples CT and mask slices perpendicular to each centerline |
| 5 | `diameter_measurement.py` | Measures diameters per slice, at the landmarks, and the PA:Ao ratio |
| 6 | `generate_report.py` | Creates an eight-page PDF report |

`run_pipeline.py` runs all six steps. Three more scripts are used before and after it:

- `create_pa_mask.py`: creates the PA and heart masks with TotalSegmentator (`heartchambers_highres`)
- `check_pa_masks.py`: checks every case and writes `pa_mask_check.csv`, including whether the scan covers the bifurcation
- `cohort_summary.py`: collects all results into one table and prints cohort statistics

## Measurements

- **15 mm landmark:** median diameter over ±2.5 mm, centred 15 mm from the bifurcation, for MPA, LPA and RPA. The main value is the area-equivalent diameter.
- **Bifurcation level:** MPA width on the axial slice at the level of the PA bifurcation, following the position used in the literature (Truong et al. 2012; Lee et al. 2015). The ascending aorta is measured on the same slice for the PA:Ao ratio.
- **Whole-vessel profile:** longest, perpendicular and area-equivalent diameter on every valid slice, and the maximum per vessel.

The pipeline also flags unreliable segments and classifies each scan as contrast, weak contrast or non-contrast, because this affects where the mask boundary lies.

## Data

The project uses CT scans from the public [TotalSegmentator dataset v2.0.1](https://doi.org/10.5281/zenodo.10047292) (CC BY 4.0); 78 cases are included. **No CT images, masks or results are stored in this repository.** Download the dataset separately and arrange it like this:

```text
dataset/
├── meta.csv
├── s0011/
│   ├── ct.nii.gz
│   ├── segmentations/            # from the dataset
│   └── heartchambers_highres/    # created by create_pa_mask.py
└── s0223/
    └── ...
```

## Requirements

The pipeline was developed and run on macOS with these versions:

| Package | Version |
|---|---|
| Python | 3.8.20 |
| VMTK | 1.5.0 |
| VTK | 9.2.6 |
| SimpleITK | 2.3.1 |
| NumPy | 1.24.4 |
| SciPy | 1.10.1 |
| pandas | 1.2.5 |
| scikit-image | 0.21.0 |
| NetworkX | 3.1 |
| Matplotlib | 3.7.5 |

VMTK is available from the `conda-forge` channel.

`create_pa_mask.py` needs [TotalSegmentator](https://github.com/wasserth/TotalSegmentator), which was installed in a separate Python environment. Its `heartchambers_highres` task requires a licence; see the TotalSegmentator page.

## Usage

Run the commands from the repository folder.

```bash
# 1. Create the masks (TotalSegmentator environment).
#    The default device is Apple MPS; use --device cpu on other computers.
python create_pa_mask.py dataset

# 2. Check the cases (VMTK environment from here on)
python check_pa_masks.py

# 3. Run the pipeline
python run_pipeline.py --case s0011       # one case
python run_pipeline.py --num-cases 200    # up to 200 cases (default: 20)

# 4. Create the cohort table
python cohort_summary.py
```

Useful options: `--start-step N` starts again from step N, and `--skip-done` skips cases that already have a report.

## Output

Each case gets its own folder, `outputs/<case>/`. The main files are:

- `report.pdf`: the case report
- `pa_diameters.csv`: diameters for every slice
- `pipeline_mode.json`: landmark values, PA:Ao ratio, quality flags and runtimes
- `centerline_mpa.vtp`, `centerline_lpa.vtp`, `centerline_rpa.vtp`: the centerlines

`outputs/cohort_summary.csv` contains one row per case.

## Limitations

- There is no manual reference measurement yet, so accuracy against a clinical reader is unknown.
- Results depend on the quality of the automatic segmentation.
- In non-contrast scans the mask tends to follow the outer vessel wall, so diameters are not directly comparable with contrast scans.

## License

The code in this repository is released under the [MIT License](LICENSE). This does not cover TotalSegmentator, its model weights or the CT datasets, which have their own licences.

## Author

Zeliha Elif Çubuk
