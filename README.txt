# 🏗️ Building Permit Status Classifier

A machine learning project that predicts the **current status of building permits** using the San Francisco Building Permits dataset.

---

## 📌 Problem Statement

Building permit datasets contain many features and complex workflows. This project aims to classify the **current status** of a permit (e.g., issued, completed, expired) based on structural, temporal, and categorical features extracted from the raw data.

---

## 📂 Dataset

- **Source:** San Francisco Building Permits (`Building_Permits.csv`)
- Contains information about permit numbers, filing dates, construction types, estimated costs, and more.

---

## ⚙️ Project Workflow

### 1. Data Preprocessing
A custom `CustomPreprocessor` class handles all cleaning and feature engineering:
- **Binary columns** — filled with `N/A` where missing
- **Date columns** — converted to datetime and used to engineer new features
- **Numeric columns** — missing values filled with median
- **Categorical columns** — missing values filled with `'Missing'`
- **Dropped columns** — irrelevant or high-cardinality columns removed

### 2. Feature Engineering
New features derived from date columns:
- `is_issued` — whether a permit was issued
- `is_completed` — whether the permit work was completed
- `has_construction_doc` — whether a construction document exists
- `approval_time_days` — days between filing and issuance
- `construction_duration_days` — days between issuance and completion

### 3. Handling Class Imbalance
- Rare permit status classes (fewer than 500 samples) are grouped into an `'other'` category
- **SMOTE** (Synthetic Minority Oversampling Technique) is applied to balance the training data

### 4. Model
- **Random Forest Classifier** with:
  - 50 estimators
  - Max depth of 15
  - Balanced class weights

### 5. Evaluation
- Model is evaluated using a **classification report** (precision, recall, F1-score)

---

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Joblib

---

## 💾 Output Files

| File | Description |
|------|-------------|
| `permit_status_model.pkl` | Saved trained model |
| `preprocessed_data.csv` | Cleaned and processed dataset |

---

## 🚀 How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn imbalanced-learn joblib

# Run the script
python Build_permits.py
```

> Make sure `Building_Permits.csv` is in the same directory before running.