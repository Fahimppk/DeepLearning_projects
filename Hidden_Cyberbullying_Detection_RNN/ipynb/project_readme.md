# Air Quality Prediction Using PyTorch ANN

A tabular regression project that builds and trains a fully connected Artificial Neural Network (ANN) in PyTorch to predict carbon monoxide concentration (`CO(GT)`) from metal-oxide sensor readings and meteorological measurements using the UCI Air Quality dataset.

## Overview

Low-cost air quality sensors often require calibration against reference-grade analyzers. This project models the relationship between five metal-oxide sensor channels, three weather variables, and ground-truth carbon monoxide (`CO(GT)`) levels while following leak-free, time-aware machine learning practices.

### Input Features
* **Sensor Channels:** `PT08.S1(CO)`, `PT08.S2(NMHC)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)`
* **Weather Measurements:** Temperature (`T`), Relative Humidity (`RH`), Absolute Humidity (`AH`)

*Note: Ground-truth measurements of other pollutants (`NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`) are intentionally excluded as inputs to keep the sensor-calibration setup realistic.*

### Prediction Target
* `CO(GT)` — True hourly averaged carbon monoxide concentration.

---

## Project Workflow

1. **Data Loading & Cleaning:**
   * Reads `AirQualityUCI.csv` using semicolon (`;`) delimiters and decimal commas (`,`).
   * Drops trailing empty rows/columns and converts the dataset's `-200` missing-value marker to `NaN`.
   * Drops rows with missing targets or unparseable timestamps and sorts records chronologically.
2. **Chronological Splitting:**
   * Splits the dataset in time order: **70% Train / 15% Validation / 15% Test** to prevent temporal data leakage.
3. **Leakage-Free Preprocessing:**
   * Fits `SimpleImputer(strategy="median")` and `StandardScaler` strictly on the training set before transforming validation and test splits.
4. **Model Architecture (`AirQualityANN`):**
   * Fully connected feed-forward neural network: `Input (8) -> 64 (ReLU, Dropout 0.20) -> 32 (ReLU, Dropout 0.10) -> 16 (ReLU) -> Output (1)`.
5. **Training & Early Stopping:**
   * Trained with `MSELoss` and `Adam` (`lr=0.001`, `weight_decay=1e-5`) for up to 100 epochs.
   * Monitors validation loss with early stopping (`patience=12`) and restores the best-performing model weights.
6. **Evaluation & Visualization:**
   * Inverse-transforms predictions back to the original `CO(GT)` scale and evaluates **MAE**, **MSE**, **RMSE**, and **$R^2$**.
   * Generates training/validation loss curves, an actual-vs-predicted scatter plot, and a test-period time-series plot.
7. **Model Persistence & Inference:**
   * Saves the trained model weights and preprocessing objects to `air_quality_ann_model.pth` and demonstrates inference on a new observation.

---

## Repository Structure

```text
├── Air_Quality_PyTorch_ANN_Project.ipynb   # Main training, evaluation, and inference notebook
├── AirQualityUCI.csv                       # UCI Air Quality dataset (download separately)
├── air_quality_ann_model.pth               # Saved model weights & preprocessors (generated after running)
└── README.md                               # Project documentation
```

---

## Getting Started

### Prerequisites
Make sure you have Python 3.8+ and the following libraries installed:

```bash
pip install torch numpy pandas scikit-learn matplotlib jupyter
```

### Dataset
Download the **Air Quality** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality) and place `AirQualityUCI.csv` in the same directory as the notebook.

### Running the Notebook
* **Local (Jupyter):**
  ```bash
  jupyter notebook Air_Quality_PyTorch_ANN_Project.ipynb
  ```
* **Google Colab:**
  Upload `Air_Quality_PyTorch_ANN_Project.ipynb` to Colab and run all cells. If `AirQualityUCI.csv` is not found in the working directory, the notebook will automatically prompt you to upload it.

---

## Results

Run the notebook and fill in your observed test-set metrics below:

| Metric | Test Set Score |
| :--- | :---: |
| **MAE** | *TBD* |
| **MSE** | *TBD* |
| **RMSE** | *TBD* |
| **$R^2$** | *TBD* |

---

## Limitations & Notes
* **Historical & Location-Specific Data:** The model is trained on a single-site historical dataset; performance may vary across different geographical locations or sensor hardware.
* **Seasonal Shift & Sensor Drift:** Because the split is chronological, seasonal differences and long-term metal-oxide sensor drift between the training and test periods can affect generalization.
* **PyTorch 2.6+ Loading Note:** Because scikit-learn preprocessors are saved alongside the state dictionary in `air_quality_ann_model.pth`, pass `weights_only=False` if reloading with `torch.load()` in PyTorch 2.6 or later.