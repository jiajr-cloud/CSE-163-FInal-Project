# NeuroMap: Inferring Brain-Region Distributions from Single-Cell RNA Sequencing Using Spatial Reference Atlases

**Course:** CSE 163, Autumn 2026  
**Author:** Jia Ruparel  
**GitHub Repository:** https://github.com/jiajr-cloud/CSE-163-FInal-Project

## Project Overview

This project investigates whether spatial reference data can be used to estimate the anatomical distribution of cell types in a non-spatial single-cell RNA sequencing dataset.

The project uses two datasets from the Allen Institute:

- **MERFISH-C57BL6J-638850-CCF:** A spatial transcriptomics dataset containing cell classifications and anatomical brain-region annotations.
- **WMB-10Xv3:** A non-spatial single-cell RNA sequencing dataset containing cell classifications but no anatomical region labels.

MERFISH is used to calculate the probability that each cell class occurs in each brain region. These probabilities are then applied to the cell-class counts in WMB-10Xv3 to estimate its regional cell distribution.

The project addresses two research questions:

1. How are different cell types distributed across anatomical regions of the brain?
2. How accurately can spatial reference data estimate the regional distribution of cells in a non-spatial dataset?

The model is evaluated using a held-out portion of the MERFISH dataset and compared against a baseline model that estimates regional distributions without considering cell class.

## Repository Structure

```text
CSE-163-FInal-Project/
│
├── data/
│   └── abc_atlas/
│       └── metadata/
│
├── eda_results/
│   ├── merfish_class_counts.csv
│   ├── merfish_region_counts.csv
│   ├── merfish_division_counts.csv
│   ├── merfish_class_region_counts.csv
│   ├── merfish_region_percentages.csv
│   ├── merfish_cell_type_percentages.csv
│   ├── wmb_10xv3_class_counts.csv
│   ├── predicted_wmb_region_counts.csv
│   ├── predicted_wmb_region_counts_long.csv
│   ├── validation_metrics.csv
│   ├── validation_region_predictions.csv
│   ├── validation_class_region_predictions.csv
│   └── generated visualizations
│
├── check.py
├── eda.py
├── eda_new.py
├── missing_data.py
├── next.py
├── prediction.py
├── prediction_visualizations.py
├── test_eda.py
├── validation.py
├── validation_visualizations.py
├── visualize.py
├── visualize2.py
├── visualizations.py
└── README.md
```

The `data/` directory contains the original datasets and is excluded from GitHub because of its size. The `eda_results/` directory contains processed tables, model predictions, validation results, and visualizations.

## Requirements

### Python libraries

The project uses the following Python libraries:

- pandas
- NumPy
- matplotlib
- seaborn
- SciPy

Install the required libraries with:

```bash
pip install pandas numpy matplotlib seaborn scipy
```

The project was developed using Python in the CSE 163 JupyterHub environment.

### Data

Download the required Allen Institute datasets and organize the files under:

```text
data/abc_atlas/metadata/
```

The project requires the MERFISH-C57BL6J-638850-CCF metadata and the Whole Mouse Brain (WMB) metadata, including the WMB-10Xv3 cell-to-cluster membership and cluster annotation files.

The scripts expect the downloaded files to use the filenames and directory structure referenced in the source code. The original data files are not included in this repository due to their large size.

Dataset documentation and downloads:

- [Allen Brain Cell Atlas](https://braincellatlas.org/)
- [Allen Institute ABC Atlas Access](https://alleninstitute.github.io/abc_atlas_access/)

## Python Files

### Data exploration and processing

- **`eda.py`**: Performs exploratory data analysis on the project datasets.
- **`eda_new.py`**: Processes MERFISH and WMB metadata, calculates cell-class and brain-region counts, examines missing data, and generates percentage tables used by the prediction model.
- **`missing_data.py`**: Examines missing values in the datasets.
- **`check.py`**: Contains checks used to inspect and verify processed data.
- **`next.py`**: Contains additional exploratory or intermediate analysis code.

### Visualization

- **`visualize.py`**: Generates visualizations from the exploratory data analysis.
- **`visualize2.py`**: Generates visualizations for the WMB dataset.
- **`visualizations.py`**: Generates MERFISH exploratory data visualizations using the processed CSV files.
- **`prediction_visualizations.py`**: Generates visualizations of the predicted WMB brain-region distributions.
- **`validation_visualizations.py`**: Analyzes and visualizes prediction errors, including absolute error, percentage error, and weighted absolute percentage error.

### Prediction and validation

- **`prediction.py`**: Applies MERFISH-derived cell-class-to-region probabilities to WMB-10Xv3 cell counts to estimate the number of cells in each anatomical brain region.
- **`validation.py`**: Splits MERFISH data into training and testing sets, trains the regional probability model on the training data, evaluates predictions on held-out data, and compares performance against a baseline.
- **`test_eda.py`**: Contains tests for checking the exploratory data analysis functions and outputs.

## Reproducing the Results

Run the following commands from the project directory:

```bash
cd "/home/jovyan/COURSE_MATERIALS/final project"
```

### 1. Exploratory data analysis

The initial data-processing scripts read the original Allen Institute datasets and generate processed count tables.

```bash
python eda_new.py
```

This step processes the MERFISH and WMB metadata and saves the resulting tables in `eda_results/`.

**Note:** This step reads large source files and may take a significant amount of time. If the processed CSV files already exist, this step does not need to be repeated.

### 2. Generate exploratory visualizations

```bash
python visualizations.py
```

This generates MERFISH visualizations using the processed CSV files.

Existing WMB visualizations can be generated with:

```bash
python visualize2.py
```

### 3. Generate WMB regional predictions

```bash
python prediction.py
```

This script calculates the regional distribution probabilities from MERFISH and applies them to WMB-10Xv3 cell-class counts.

The main outputs are:

- `predicted_wmb_region_counts.csv`
- `predicted_wmb_region_counts_long.csv`

### 4. Visualize prediction results

```bash
python prediction_visualizations.py
```

This generates plots showing the predicted brain-region distributions and the distribution of cell classes across predicted regions.

### 5. Validate the prediction model

```bash
python validation.py
```

This script:

1. Splits MERFISH cells into training and testing sets using an 80/20 split.
2. Calculates cell-class-to-region probabilities using the training data.
3. Predicts regional cell counts for the held-out test data.
4. Compares the model against a baseline that does not account for cell class.
5. Saves validation metrics and prediction tables.

The random seed is set to 42 to make the split reproducible.

**Note:** This step reads the large MERFISH metadata file and may take several minutes.

### 6. Generate validation visualizations

```bash
python validation_visualizations.py
```

This generates visualizations of actual versus predicted regional counts and analyzes the largest prediction errors.

### 7. Run tests

```bash
python test_eda.py
```

This runs the project's test program.

## Model and Evaluation

For each cell class, the model calculates the probability of a cell belonging to each anatomical brain region:

\[
P(\text{region} \mid \text{cell class}) =
\frac{\text{cells of that class in the region}}
{\text{total cells of that class}}
\]

The probabilities are multiplied by the WMB-10Xv3 cell counts for each shared cell class to estimate regional cell counts.

The model is evaluated using:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted regional cell counts.
- **Pearson Correlation:** Measures the relationship between actual and predicted regional counts.
- **Weighted Absolute Percentage Error (WAPE):** Measures total absolute prediction error relative to the total actual cell count.

The baseline model uses the overall regional distribution in the MERFISH training data without accounting for cell class.

## Important Limitations

- WMB-10Xv3 does not contain anatomical region labels, so its predicted regional distributions cannot be directly validated against known WMB locations.
- The model only predicts distributions for cell classes shared between MERFISH and WMB-10Xv3.
- The validation evaluates performance on held-out MERFISH data from the same dataset, rather than an independent spatial dataset.
- Predicted regional counts represent estimated distributions, not the anatomical coordinates of individual cells.

## References

- Allen Institute. [Allen Brain Cell Atlas](https://braincellatlas.org/).
- Allen Institute. [ABC Atlas Access Documentation](https://alleninstitute.github.io/abc_atlas_access/).
- pandas documentation: https://pandas.pydata.org/docs/
- NumPy documentation: https://numpy.org/doc/
- Matplotlib documentation: https://matplotlib.org/stable/