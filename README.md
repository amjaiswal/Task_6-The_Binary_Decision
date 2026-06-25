# 🩺 Task 06 - Binary Classification using Logistic Regression

## 📌 Project Overview

This project implements a Binary Classification model using the Breast Cancer Wisconsin Dataset.

The objective is to classify a tumor as:

- **Benign (0)**
- **Malignant (1)**

The project includes complete data preprocessing, model training, evaluation, visualization, threshold analysis, and model saving.

---

# 📂 Dataset

**Dataset Name:**
Breast Cancer Wisconsin Diagnostic Dataset

Target Variable:

- M → Malignant (Cancer)
- B → Benign (Non-Cancer)

Total Records:

- 569 Samples

Features:

- 30 Numerical Features

---

# 🚀 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

---

# 📁 Project Structure

```
Task06_Binary_Classifier/

├── dataset/
│   └── data.csv
│
├── models/
│   ├── logistic_regression_model.pkl
│   └── scaler.pkl
│
├── output/
│   ├── diagnosis_distribution.png
│   ├── correlation_heatmap.png
│   ├── histograms.png
│   ├── boxplot.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── precision_recall_curve.png
│
├── notebook/
├── src/
│
├── main.py
├── README.md
└── requirements.txt
```

---

# ⚙️ Project Workflow

1. Load Dataset
2. Remove unnecessary columns
3. Perform Exploratory Data Analysis (EDA)
4. Visualize the data
5. Encode target labels
6. Scale features
7. Split dataset into training and testing sets
8. Train Logistic Regression model
9. Make predictions
10. Evaluate the model
11. Generate Confusion Matrix
12. Calculate Accuracy, Precision, Recall, and F1 Score
13. Plot ROC Curve
14. Plot Precision-Recall Curve
15. Perform Threshold Analysis
16. Save trained model

---

# 📊 Model Performance

| Metric | Score |
|---------|--------|
| Accuracy | 97.37% |
| Precision | 97.62% |
| Recall | 95.35% |
| F1 Score | 96.47% |
| AUC Score | 0.9974 |

---

# 📈 Visualizations

The project generates the following graphs:

- Diagnosis Distribution
- Correlation Heatmap
- Histograms
- Boxplot
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

All graphs are saved inside the **output/** folder.

---

# ▶️ How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---

# 💾 Saved Model

The trained Logistic Regression model is saved in:

```
models/logistic_regression_model.pkl
```

The feature scaler is saved in:

```
models/scaler.pkl
```

---

# 📌 Learning Outcomes

This project demonstrates:

- Binary Classification
- Logistic Regression
- Data Preprocessing
- Feature Scaling
- Model Evaluation
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Threshold Selection
- Model Serialization using Joblib

---

# 👨‍💻 Author

**Amar Jaiswal**