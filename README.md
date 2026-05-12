# PEMS Traffic Occupancy Classification

This project focuses on classifying traffic occupancy patterns into specific days of the week (Monday-Sunday) using the PEMS dataset. The pipeline includes data preprocessing, advanced feature engineering (time-slot statistics, FFT), dimensionality reduction (PCA), traditional machine learning benchmarking (Random Forest, SVM, XGBoost), and deep learning modeling (MLP, TabTransformer, ResNet/Informer).

---

## Getting Started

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

### 3. Project Structure
```bash
.
├── data/
│   ├── raw/                    # Raw data downloaded from UCI
│   └── processed/              # Processed data and engineered features
├── models/                     # Deep learning models
│   ├── MLP.py                  # Baseline Multi-Layer Perceptron
│   ├── tabtransformer.py       # TabTransformer model for tabular data
│   └── resnet.py               # Time series models using tsai/fastai (ResNet, Informer)
├── notebooks/                  # Jupyter notebooks for the analysis pipeline
│   ├── preprocessing_and_eda.ipynb
│   ├── feature_engineering.ipynb
│   └── modeling.ipynb
├── src/
│   └── download_data.py        # Script to download and extract dataset
├── requirements.txt
└── README.md
```

### 4. Running the Pipeline

To reproduce the analysis and train the models, please execute the files in the following exact order:

#### Step 1: Download the Data
Run the download script to automatically fetch the dataset from the UCI repository, extract it into the `data/raw/` directory, and initialize the `data/processed/` folder.
```bash
python3 src/download_data.py
```

#### Step 2: Preprocessing and EDA
Open and run **`notebooks/preprocessing_and_eda.ipynb`**.
- **What it does:** Cleans the raw `.txt` files, visualizes data distributions, daily occupancy profiles, heatmaps, and low-pass filtering. Outputs cleaned data into the `data/processed/` folder.

#### Step 3: Feature Engineering
Open and run **`notebooks/feature_engineering.ipynb`**.
- **What it does:** Processes the cleaned data to extract meaningful features, including PCA components, temporal statistics across specific time slots (e.g., AM/PM peaks), and frequency-domain features using Fast Fourier Transform (FFT). Saves engineered features for modeling.

#### Step 4: Traditional Machine Learning Models
Open and run **`notebooks/modeling.ipynb`**.
- **What it does:** Trains and evaluates traditional machine learning models (Random Forest, SVM, XGBoost) on the engineered features. Outputs performance metrics, confusion matrices, and ROC curves.

#### Step 5: Deep Learning Models (Optional / Advanced)
Once the features are processed, you can train and compare various deep learning architectures using the scripts in the `models/` directory:
- **MLP Baseline:** `python3 models/MLP.py`
- **TabTransformer:** `python3 models/tabtransformer.py`
- **Time Series Models (ResNet/Informer):** `python3 models/resnet.py`

---