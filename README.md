# SEM-killer-defect-detection

This project demonstrates a semi-automated computer vision workflow for identifying fatigue-critical killer defects in SEM fractography images. The user draws a rough polygon around a candidate region, and the pipeline refines the contour automatically with OpenCV-based edge detection and morphology. The repository also includes utilities for filename standardisation, magnification-aware scaling, and manual downstream labeling.

## Business / Scientific Problem

In failure analysis and defect-driven materials research, the bottleneck is often not model training but data preparation and annotation. SEM images arrive with inconsistent filenames, mixed file formats, different magnifications, and visually complex fracture surfaces. A useful workflow needs to:

- clean and standardise incoming microscopy files,
- preserve specimen metadata such as view (`TOP` / `LEFT`) and magnification,
- support human-in-the-loop contour selection rather than fully manual tracing,
- extract consistent defect regions for downstream measurement or labeling,
- organise labeled images for later analytics or machine-learning work.

This repository is a portfolio-friendly version of that workflow. It focuses on reproducible image-processing and annotation logic rather than confidential project data.

## What This Project Demonstrates

- Data cleaning and filename standardisation from raw SEM exports
- Image I/O across PNG and TIFF, including 16-bit grayscale handling
- Magnification-aware scale conversion for defect measurements
- Human-in-the-loop contour refinement with OpenCV
- Manual labeling workflow for downstream `I / S` position classes
- Clean Python scripting instead of ad hoc notebook-only analysis

## Workflow Overview

1. Standardise filenames into a consistent format such as `TOP_03_200x.png`.
2. Load SEM images and convert mixed-depth files into analysis-ready grayscale arrays.
3. Let the user draw a rough polygon around the suspected killer defect.
4. Refine the candidate contour automatically inside that region of interest.
5. Save annotated overlays and contour metadata for later measurement.
6. Optionally review images one by one and assign manual downstream labels such as `I` or `S`. `I`: internal defect; `S`: surface defect. 

## Example Images

### Raw SEM Inputs

<p>
  <img src="data/sample_images/raw/left_01_200x_raw.png" width="48%" alt="Raw SEM image - left 01">
  <img src="data/sample_images/raw/top_11_200x_raw.png" width="48%" alt="Raw SEM image - top 11">
</p>

### Semi-Automated Contour Overlays

<p>
  <img src="data/sample_images/annotated/left_01_200x_annotated.png" width="48%" alt="Annotated SEM image - left 01">
  <img src="data/sample_images/annotated/top_11_200x_annotated.png" width="48%" alt="Annotated SEM image - top 11">
</p>

The blue contour shows the coarse human initialization. The yellow contour shows the refined defect outline selected by the contour-detection step.

## Repository Structure

```text
sem-killer-defect-detection/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- data/
|   |-- sample_images/
|   |   |-- raw/
|   |   `-- annotated/
|   `-- sample_labels.csv
|-- outputs/
`-- src/
    |-- sem_utils.py
    |-- standardize_filenames.py
    |-- semi_auto_contour.py
    `-- label_defect_position.py
```

## Quick Start

### 1. Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Standardise incoming filenames

```bash
python src/standardize_filenames.py \
  --source-dir incoming_images \
  --destination-dir cleaned_images \
  --position TOP \
  --copy
```

### 3. Run the semi-automated contour workflow

```bash
python src/semi_auto_contour.py \
  --input-dir data/sample_images/raw \
  --output-dir outputs/annotated
```

During review:

- left click to add polygon points,
- `Enter` to close the region,
- `Enter` again to accept the refined contour,
- `n` to keep the hand-drawn contour,
- `r` to redraw,
- `Esc` to skip the image.

### 4. Create or update manual `I / S` labels

```bash
python src/label_defect_position.py \
  --image-dir data/sample_images/raw \
  --output-csv outputs/sample_positions.csv \
  --sort-dir outputs/sorted_by_label
```

## Sample Metadata

The included [sample_labels.csv](data/sample_labels.csv) file shows the kind of review table produced during manual downstream classification:

- `filename`
- `specimen_id`
- `new_id`
- `manual_position_label`

## Why This Is Strong For A Data Scientist Portfolio

- It shows real-world messy-data handling rather than a toy clean dataset.
- It combines computer vision, annotation design, metadata engineering, and reproducibility.
- It makes clear where human expertise enters the loop and where automation adds value.
- It is easy to explain in interviews because the inputs, interaction, and outputs are visually obvious.

## Confidentiality Note

- The repository only includes a small, renamed subset of SEM images for demonstration.
- Filenames and sample assets are simplified for portfolio use.
- The project is intended to show workflow design, not to expose a proprietary industrial dataset.
