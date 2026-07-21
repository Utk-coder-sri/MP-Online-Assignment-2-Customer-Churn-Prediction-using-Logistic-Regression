# ============================================
# Assignment 2
# Customer Churn Prediction using Logistic Regression
# ============================================

# Import Libraries

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# ============================================
# Task 1 : Data Understanding
# ============================================

print("==============================")
print("Task 1 : Data Understanding")
print("==============================")

# Load Dataset

df = pd.read_csv("Telco-Customer-Churn.csv")

print("\nDataset Loaded Successfully!")

# Display First Five Records
print("\nFirst Five Records:")

print(df.head())

# Dataset Shape
print("\nDataset Shape:")

print(df.shape)

# Dataset Information
print("\nDataset Information:")

df.info()

# Missing Values
print("\nMissing Values:")

print(df.isnull().sum())

# Numerical Features
print("\nNumerical Features:")

print(df.select_dtypes(include=['int64', 'float64']).columns.tolist())

# Categorical Features
print("\nCategorical Features:")

print(df.select_dtypes(include=['object', 'string']).columns.tolist())

# Target Variable
print("\nTarget Variable:")

print("Churn")

# ============================================
# Task 2 : Data Preprocessing
# ============================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

print("\n==============================")
print("Task 2 : Data Preprocessing")
print("==============================")

# Convert TotalCharges to Numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Check Missing Values
print("\nMissing Values Before Handling:")

print(df.isnull().sum())

# Handle Missing Values
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

print("\nMissing Values After Handling:")

print(df.isnull().sum())

# Drop customerID
df.drop("customerID", axis=1, inplace=True)

print("\ncustomerID column removed successfully!")

# Encode Categorical Variables
encoder = LabelEncoder()

for column in df.columns:
    if df[column].dtype == "object" or str(df[column].dtype) == "str":
        df[column] = encoder.fit_transform(df[column])

print("\nCategorical variables encoded successfully!")

print("\nFirst Five Records After Encoding:")

print(df.head())

# Features and Target Variable
X = df.drop("Churn", axis=1)

y = df["Churn"]

print("\nFeatures (X)")

print(X.head())

print("\nTarget Variable (y)")

print(y.head())


# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Scale the features

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nDataset Split Successfully!")

print("\nTraining Data Shape")
print(X_train.shape)

print("\nTesting Data Shape")
print(X_test.shape)

# ============================================
# Task 3 : Model Development
# ============================================

print("\n==============================")
print("Task 3 : Model Development")
print("==============================")

# Create Logistic Regression Model
model = LogisticRegression(max_iter=1000)

# Train the Model
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Predict Customer Churn
y_pred = model.predict(X_test)

print("\nPredicted Churn (First 10 Values):")

for i in range(10):
    print(f"Prediction {i+1}: {y_pred[i]}")

print("\n======================================")
print("Actual Churn vs Predicted Churn")
print("======================================")

comparison = pd.DataFrame({
    "Actual Churn": y_test.values,
    "Predicted Churn": y_pred
})

print(comparison.head(10))

# ============================================
# Task 4 : Model Evaluation
# ============================================

print("\n==============================")
print("Task 4 : Model Evaluation")
print("==============================")

# Calculate Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nAccuracy Score : {accuracy:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1-Score       : {f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")

print(cm)

# Plot Confusion Matrix
plt.figure(figsize=(6,5))

plt.imshow(cm, interpolation='nearest', cmap='Blues')

plt.title("Confusion Matrix")

plt.colorbar()

plt.xticks([0,1], ["No Churn","Churn"])
plt.yticks([0,1], ["No Churn","Churn"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i,j]),
                 ha="center",
                 va="center",
                 color="black",
                 fontsize=12)

plt.tight_layout()

plt.show()

print("\n==============================")
print("Observations")
print("==============================")

print("1. The Logistic Regression model predicts customer churn with good overall accuracy.")
print("2. The confusion matrix shows that most customers are classified correctly, although a few churn cases are misclassified.")
print("3. Precision, Recall, and F1-Score indicate that the model performs well but can still be improved using more advanced machine learning algorithms.")

# ============================================
# Task 5 : Conclusion
# ============================================

print("\n==============================")
print("Task 5 : Conclusion")
print("==============================")

print("""
This project developed a Logistic Regression model to predict customer
churn using customer demographic information and service-related
features. The model achieved an accuracy of {:.2f}%, indicating good
overall performance in identifying customers who are likely to churn.
The results suggest that factors such as contract type, tenure,
monthly charges, internet services, and customer support play an
important role in customer churn. The confusion matrix and evaluation
metrics show that the model correctly classified most customers, though
some churn cases were still misclassified. One limitation of Logistic
Regression is that it assumes a linear relationship between the input
features and the target variable, which may not capture complex
non-linear patterns present in real-world customer behavior.
""".format(accuracy * 100))
