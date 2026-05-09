# 🚦 PEMS Traffic Occupancy Classification

This project focuses on classifying traffic occupancy patterns into specific days of the week (Monday-Sunday) using the PEMS dataset. The pipeline includes data preprocessing, advanced feature engineering (time-slot statistics, FFT), dimensionality reduction (PCA), and machine learning benchmarking (Random Forest, SVM, XGBoost).

---

## 🚀 Getting Started

Follow these steps to set up the environment and run the analysis.

### 1. Clone the Repository
```bash
git clone https://github.com/Dangtooo/time-series.git
cd time-series
```

### 2. Setup the Environment
Install the required dependencies using `pip`:
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
- Download the dataset from the UCI Machine Learning Repository: [PEMS-SF Dataset](https://archive.ics.uci.edu/dataset/204/pems+sf)
- Create a folder named `dataset` in the root directory.
- Extract all downloaded files into the `dataset/` folder.

Your structure should look like this:
```bash
.
├── dataset/                    # Raw data from UCI
│   ├── PEMS_train
│   ├── PEMS_test
│   ├── PEMS_trainlabels
│   └── ... 
├── notebooks/                  # Jupyter notebooks for the analysis pipeline
│   ├── preprocessing_and_eda.ipynb
│   ├── feature_engineering.ipynb
│   └── modeling.ipynb
├── requirements.txt
└── README.md
```

### 4. Run the Pipeline
The project is divided into three modular notebooks. Run them in the following order:

1. **`notebooks/preprocessing_and_eda.ipynb`**: Cleans the raw `.txt` files, saves them as CSVs in the `data/` folder, and visualizes data distributions, daily occupancy profiles, heatmaps, and low-pass filtering.
2. **`notebooks/feature_engineering.ipynb`**: Processes the cleaned data to extract meaningful features, including PCA components, temporal statistics across specific time slots (e.g., AM/PM peaks), and frequency-domain features using Fast Fourier Transform (FFT).
3. **`notebooks/modeling.ipynb`**: Trains and evaluates machine learning models (Random Forest, SVM, XGBoost) on the engineered features. It outputs performance metrics, confusion matrices, and ROC curves.

**Note**: Intermediate processed data and features will be automatically saved to a `data/` directory generated during the execution of the notebooks.