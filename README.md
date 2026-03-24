# 🚦 PEMS Traffic Occupancy Classification

This project focuses on classifying traffic occupancy patterns into specific days of the week (Monday-Sunday) using the PEMS dataset. It includes dimensionality reduction (PCA), and machine learning benchmarking (Random Forest, SVM, XGBoost).

---

## 🚀 Getting Started

Follow these steps to set up the environment and run the analysis.

### 1. Clone the Repository
```bash
git clone https://github.com/Dangtooo/time-series.git
cd <your-project-folder>
```
### 2. Download the Dataset
- Download the dataset via: https://archive.ics.uci.edu/dataset/204/pems+sf

### 3. Setup Data Directory
To ensure the code runs correctly, you must organize the files as follows:
- Create a folder named dataset in the root directory.
- Extract/Move all downloaded files into the dataset/ folder.

Your structure should look like this:
```bash
.
├── dataset/
│   ├── PEMS_train
│   ├── PEMS_test
│   ├── PEMS_trainlabels
│   └── ... (other data files)
├── preprocessing.ipynb
└── README.md
```

### 4. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost
```

### 5. Run
Open your ```preprocessing.ipynb``` and run the whole file. You will see the EDA, processing and modeling procedure.