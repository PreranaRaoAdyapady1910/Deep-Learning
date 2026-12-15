# DL Lab 4 – Breast Cancer Wisconsin Classification

This project converts the original Google Colab notebook into a modular Python
project that can be run from VS Code.

## What the notebook does

- Loads the Breast Cancer Wisconsin CSV dataset.
- Removes the `id` and `Unnamed: 32` columns when present.
- Encodes diagnosis: `B` (Benign) = `0`, `M` (Malignant) = `1`.
- Splits the data into 70% training and 30% testing using `random_state=42`
  and stratification.
- Trains a Decision Tree classifier.
- Trains a Logistic Regression classifier with `StandardScaler`.
- Reports training and testing accuracy, precision, recall, and F1-score.
- Prints confusion matrices and saves a comparison plot.
- Compares the models using their test F1-scores.

## Project structure

```text
DL-LAB4-Breast-Cancer/
├── configs/
│   └── lab4.yaml
├── data.csv                 # Add the dataset here
├── models/                  # Reserved for saved model files
├── notebooks/
│   └── lab4_breast_cancer_original.ipynb
├── results/                 # Generated output files
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── evaluate.py
│   ├── model.py
│   ├── train.py
│   ├── utils.py
│   └── visualize.py
├── tests/
│   └── test_model.py
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Setup in VS Code

Open this project folder in VS Code. Open the integrated terminal in the
project root and run:

### 1. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Add the dataset

Place the Breast Cancer Wisconsin dataset CSV in the project root and name it:

```text
data.csv
```

The CSV should contain the `diagnosis` column with `B` and `M` labels.
The original Colab notebook refers to `/content/data.csv`; this project uses
a local relative path configured in `configs/lab4.yaml`.

### 4. Run the project

From the project root:

```powershell
python -m src.train
```

### 5. View results

After a successful run, the `results/` folder will contain:

- `model_comparison.csv`
- `confusion_matrices.png`

## Configuration

Change dataset path, test split, random seed, and model parameters in
`configs/lab4.yaml`.
