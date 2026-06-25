import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
import os
import pandas as pd

if not os.path.exists("dataset/data.csv"):
    print("Error: Dataset not found!")
    exit()

df = pd.read_csv("dataset/data.csv")

# Remove unnecessary columns
df.drop(columns=["Unnamed: 32", "id"], inplace=True)

# -----------------------------
# Basic Information
# -----------------------------
print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDiagnosis Count:")
print(df["diagnosis"].value_counts())

# ---------------------------------------
# Diagnosis Distribution
# ---------------------------------------

plt.figure(figsize=(6,4))

sns.countplot(x="diagnosis", data=df)

plt.title("Diagnosis Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Count")

plt.savefig("output/diagnosis_distribution.png")

plt.show()

# ---------------------------------------
# Correlation Heatmap
# ---------------------------------------

plt.figure(figsize=(16,12))

corr = df.drop("diagnosis", axis=1).corr()

sns.heatmap(corr,
            cmap="coolwarm")

plt.title("Feature Correlation Heatmap")

plt.savefig("output/correlation_heatmap.png")

plt.show()

# ---------------------------------------
# Histograms
# ---------------------------------------

df.drop("diagnosis", axis=1).hist(
    figsize=(18,15)
)

plt.savefig("output/histograms.png")

plt.show()

# ---------------------------------------
# Boxplot
# ---------------------------------------

plt.figure(figsize=(18,8))

sns.boxplot(data=df.drop("diagnosis", axis=1))

plt.xticks(rotation=90)

plt.title("Feature Boxplot")

plt.savefig("output/boxplot.png")

plt.show()

# ---------------------------------------
# Step 6 - Data Preprocessing
# ---------------------------------------

# Convert M/B to 1/0
df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})

print("\nDiagnosis After Encoding:")
print(df["diagnosis"].value_counts())

# Features and Target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)

# Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFirst 5 Scaled Rows:")
print(X_scaled[:5])


# ---------------------------------------
# Step 7 - Train Test Split
# ---------------------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting Data Shape:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# ---------------------------------------
# Step 8 - Train Logistic Regression Model
# ---------------------------------------

from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(random_state=42)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# ---------------------------------------
# Step 9 - Make Predictions
# ---------------------------------------

# Predict class labels
y_pred = model.predict(X_test)

# Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

print("\nFirst 10 Predictions:")
print(y_pred[:10])

print("\nFirst 10 Actual Values:")
print(y_test.values[:10])

print("\nFirst 10 Prediction Probabilities:")
print(y_prob[:10])

# ---------------------------------------
# Step 10 - Confusion Matrix
# ---------------------------------------

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# ---------------------------------------
# Confusion Matrix Heatmap
# ---------------------------------------

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("output/confusion_matrix.png")

plt.show()


# ---------------------------------------
# Step 11 - Evaluation Metrics
# ---------------------------------------

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nEvaluation Metrics")
print("-" * 30)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ---------------------------------------
# Step 12 - ROC Curve
# ---------------------------------------

from sklearn.metrics import roc_curve, roc_auc_score

# Calculate ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Calculate AUC Score
auc_score = roc_auc_score(y_test, y_prob)

print("\nAUC Score:", round(auc_score, 4))

# Plot ROC Curve
plt.figure(figsize=(6,5))

plt.plot(fpr, tpr, label=f"AUC = {auc_score:.4f}")

plt.plot([0,1], [0,1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig("output/roc_curve.png")

plt.show()


# ---------------------------------------
# Step 13 - Precision Recall Curve
# ---------------------------------------

from sklearn.metrics import precision_recall_curve

# Calculate Precision-Recall values
precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

# Plot Precision-Recall Curve
plt.figure(figsize=(6,5))

plt.plot(recall, precision, color="green")

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve")

plt.savefig("output/precision_recall_curve.png")

plt.show()

# ---------------------------------------
# Step 14 - Threshold Selection
# ---------------------------------------

threshold = 0.4

y_pred_threshold = (y_prob >= threshold).astype(int)

from sklearn.metrics import confusion_matrix

cm_threshold = confusion_matrix(y_test, y_pred_threshold)

print("\nThreshold Used:", threshold)
print("\nConfusion Matrix with New Threshold:")
print(cm_threshold)

# ---------------------------------------
# Step 15 - Save Model
# ---------------------------------------

import joblib

# Save trained model
joblib.dump(model, "models/logistic_regression_model.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel saved successfully!")
print("Location: models/logistic_regression_model.pkl")

print("\nScaler saved successfully!")
print("Location: models/scaler.pkl")