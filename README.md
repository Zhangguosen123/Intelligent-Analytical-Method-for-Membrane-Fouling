# Unified Membrane Fouling Model Analysis

This repository provides the raw membrane-flux data, model-fitting scripts, performance evaluation workflow, and uncertainty estimation used in the associated manuscript. The repository is intended to improve transparency and reproducibility by making the data-processing workflow, model implementation, fitting settings, evaluation metrics, and uncertainty estimates publicly available.

The scripts analyze membrane fouling behavior under BSA, HA, and SA conditions and compare the proposed unified fouling model with classical Hermia fouling models.

## Repository Structure

```text
.
├── data/
│   ├── BSA/        # Raw BSA flux data in CSV format
│   ├── HA/         # Raw HA flux data in CSV format
│   └── SA/         # Raw SA flux data in CSV format
├── scripts/
│   ├── 0.BSA-GA_Analysis_0.25-0.65.py
│   ├── 0.HA-GA_Analysis_0.25-0.65.py
│   ├── 0.SA-GA_Analysis_0.25-0.65.py
│   ├── *_Plot_Fitting+Performance_Analysis+Confidence_Interval.py
│   ├── *_Plot_Fitting+Performance_Analysis+Boxplot_Optimization.py
│   └── *_vs_Classic_Hermia_Models.py
├── results/        # Output metric CSV files
├── figures/        # Output PDF figures
└── README.md
```

The scripts can also be stored directly in the repository root. In that case, users only need to set `folder_path`, `fig_out_dir`, and `csv_out_dir` at the beginning of each script before running the analysis.

## Data Format

Each CSV file represents one independent membrane filtration experiment. The scripts support both Chinese and English column names, but the following standard column names are recommended:

| Column name | Description |
|---|---|
| `time_s` | Filtration time, unit: s |
| `flux` | Actual membrane flux |

The original experimental files may also contain the following columns:

| Original item | 
|---|---|
 | `No.` |
| `Time (s)` |
| `Cumulative Volume (mL)` |
| `Volume per 5 s` |
| `Average Volume per 5 s` |
| `Actual Flux` |
| `Membrane Pore Size` |

Only filtration time and actual flux are used for model fitting. The scripts support multiple encodings, including `utf-8-sig`, `utf-8`, `gbk`, and `latin1`, to reduce file-reading errors caused by different CSV export settings.

## Model Description

The proposed unified fouling model is optimized using a genetic algorithm. The fitted parameters are:

```text
Ks, Kc, Kb, Ki, a, b
```

The model is written as:

```text
J(t) = J0 × (1 + c1 t)^(-2a) × exp(-b c2 t)
       × (1 + c3 t)^(-(1-b)) × (1 + c4 t)^(-(1-a)/2)
```

where:

```text
c1 = 10 Ks J0 / 2
c2 = 10 Kb
c3 = 10 Ki J0
c4 = 20 Kc J0²
```

`Ks`, `Kc`, `Kb`, and `Ki` correspond to different fouling-related mechanisms in the unified model. The model is fitted to the whole filtration curve and to three segmented regions.

The default segmentation ratios are:

```text
0.25 and 0.65
```

These ratios divide the filtration process into early, middle, and late fouling stages, enabling stage-specific analysis of fouling behavior.

## Comparison with Classical Hermia Models

The `*_vs_Classic_Hermia_Models.py` scripts compare the proposed unified model with four classical Hermia models:

1. Complete blocking
2. Standard blocking
3. Intermediate blocking
4. Cake filtration

The comparison is based on `NRMSE` and `MAPE`, with per-group figures and summary CSV files exported for quantitative comparison.

## Uncertainty and Performance Evaluation

To improve reproducibility and address uncertainty, this repository reports:

- Per-group fitting curves in PDF format;
- Whole-curve and segmented fitting results;
- `R²`, `MSE`, `RMSE`, `NRMSE`, and `MAPE`;
- Residual-based 95% prediction/confidence bands;
- Boxplots and violin plots for NRMSE and MAPE;
- Quantitative comparison between the unified model and Hermia models;
- `run_log.csv` and `run_log.txt` documenting data reading, data cleaning, and skipped files.

The confidence-interval scripts estimate approximate 95% prediction bands using the residual standard deviation and `z = 1.96`. These bands are used to visualize the uncertainty range of the fitted flux curves.

## Requirements

Python 3.8 or newer is recommended.

Install the required packages with:

```bash
pip install numpy pandas matplotlib scikit-learn scipy
```

## Usage

Before running a script, set the input and output paths at the beginning of the script:

```python
folder_path = r"./data/HA"
fig_out_dir = r"./figures/HA"
csv_out_dir = r"./results/HA"
```

Then run the corresponding script. For example:

```bash
python 0.HA-GA_Analysis_0.25-0.65_Plot_Fitting+Performance_Analysis+Confidence_Interval.py
```

Use the corresponding BSA, HA, or SA script for each dataset.

## Reproducibility Settings

The genetic algorithm uses a fixed random seed:

```python
RANDOM_SEED = 42
```

Default GA settings are:

```python
GA_POP = 80
GA_GEN = 150
GA_MUT = 0.10
GA_ELITE = 2
```

Parameter bounds are:

```text
Ks, Kc, Kb, Ki: 0-1
a, b: 0.05-1
```

These settings allow the results to be reproduced when using the same raw data, scripts, and software environment.

## Output Files

Typical output files include:

```text
*_fitting_metrics*.csv
*_Unified_vs_Hermia_metrics*.csv
*_group_XXX_whole.pdf
*_group_XXX_early.pdf
*_group_XXX_middle.pdf
*_group_XXX_late.pdf
*_NRMSE_box.pdf
*_NRMSE_violin.pdf
*_MAPE_box.pdf
*_MAPE_violin.pdf
run_log.csv
run_log.txt
```

## Notes on Reproducibility

The scripts retain the full data-processing workflow, including robust CSV reading, column-name normalization, data cleaning, whole-curve fitting, segmented fitting, model comparison, uncertainty estimation, and performance-metric export. This makes it possible to trace each result back to the corresponding raw CSV file and script configuration.

