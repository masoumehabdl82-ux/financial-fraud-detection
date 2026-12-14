# Financial Fraud Detection

### An Adaptive Framework for Financial Fraud Detection using TemporalGraphGRU and ADWIN

## 1. Overview

This project presents an adaptive framework for financial fraud detection by combining a temporal graph-based deep learning model with an online concept drift detection mechanism.

The proposed framework uses **TemporalGraphGRU** to learn transaction patterns and account interaction histories. It also integrates **ADWIN** to detect changes in transaction behavior and adapt the decision threshold using delayed feedback.

## 2. Proposed Method

The framework consists of two main components:

- **TemporalGraphGRU:** Extracts temporal patterns from source and destination account histories using GRU networks and combines them with transaction-level features.
- **ADWIN-based Threshold Adaptation:** Monitors prediction errors using delayed feedback and dynamically adjusts the decision threshold to control the false positive rate.

The model is trained using focal loss to address class imbalance.

## 3. Implementation Pipeline

The project is implemented in Python through the following scripts:

| File | Description |
|---|---|
| `01_prepare_paysim.py` | Dataset preprocessing |
| `02_create_splits.py` | Chronological data splitting |
| `03_build_graph.py` | Temporal graph construction |
| `04_compact_graph.py` | Graph data preparation |
| `05_train_model.py` | TemporalGraphGRU training |
| `06_evaluate.py` | Delayed-feedback adaptive evaluation |
| `07_final_test.py` | Final model evaluation |
| `08_make_plots.py` | Performance visualization |

## 4. Experimental Results

The final evaluation compares the baseline model with the proposed adaptive framework.

| Metric | Baseline | Adaptive |
|---|---:|---:|
| Precision | 0.8600 | 0.8516 |
| Recall | 0.2071 | 0.2832 |
| F1-score | 0.3338 | 0.4250 |
| FPR | 0.000251 | 0.000367 |

The adaptive framework achieves higher recall and F1-score, with a small reduction in precision.
### Result Visualizations

**Performance Comparison**

![Performance Comparison](figures/delayed_performance.png)

**False Positive Rate Comparison**

![FPR Comparison](figures/delayed_fpr_comparison.png)

**Adaptive Threshold Changes**

![Threshold Adaptation](figures/delayed_threshold_changes.png)

## 5. Dataset and Reproducibility

The experiments use the PaySim financial transaction dataset.

The dataset and generated model artifacts are not included in this repository. The dataset must be obtained separately and placed in the input directory configured in the preprocessing script.

All source code and implementation scripts are provided in this repository.

## 6. Repository Structure

```text
financial-fraud-detection/
│
├── 01_prepare_paysim.py
├── 02_create_splits.py
├── 03_build_graph.py
├── 04_compact_graph.py
├── 05_train_model.py
├── 06_evaluate.py
├── 07_final_test.py
├── 08_make_plots.py
├── README.md
└── .gitignore
```

## 7. Execution

Run the scripts sequentially from the project root directory, beginning with dataset preprocessing and ending with visualization.

```bash
python 01_prepare_paysim.py
python 02_create_splits.py
python 03_build_graph.py
python 04_compact_graph.py
python 05_train_model.py
python 06_evaluate.py
python 07_final_test.py
python 08_make_plots.py
```


