# Customer Churn Prediction using Logistic Regression

## Objective

The objective of this project is to build a Logistic Regression model that predicts whether a telecom customer is likely to churn based on customer demographics, account information, and subscribed services. The project demonstrates the complete machine learning workflow, including data understanding, preprocessing, model development, and performance evaluation.

## Made By:

### Name: Utkrisht Srivastava
### Registration Number: 23MIP10139
### Application Number: IN26012359

## Dataset Link

Dataset Link:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Dataset Name:

Telco Customer Churn

Note:
The dataset is not included in this repository. Download it from the Kaggle link above and place the CSV file in the same folder as the Python program before running the project.

## Libraries Used

- pandas
- numpy
- matplotlib
- scikit-learn

## Methodology

1. Loaded the dataset using Pandas.
2. Displayed the first five records.
3. Identified numerical features, categorical features, and target variable.
4. Converted the TotalCharges column into numeric format.
5. Handled missing values.
6. Removed the customerID column.
7. Encoded categorical variables using LabelEncoder.
8. Split the dataset into 80% training data and 20% testing data.
9. Standardized the feature values using StandardScaler.
10. Built a Logistic Regression model.
11. Predicted customer churn.
12. Evaluated the model using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

## Results

Model Evaluation

- Accuracy Score: 0.8155
- Precision: 0.6771
- Recall: 0.5791
- F1-Score: 0.6243

The Logistic Regression model achieved good overall accuracy and correctly classified most customer records. The confusion matrix shows that the model performs well for non-churn customers while some churn cases are still misclassified.

## Conclusion

A Logistic Regression model was successfully developed for customer churn prediction using customer demographic and service-related features. The model achieved good predictive performance with an accuracy of approximately 81.55%. Features such as contract type, tenure, monthly charges, internet services, and payment method contributed significantly to predicting customer churn. The confusion matrix indicated that most customers were classified correctly, although some churn cases were incorrectly predicted. One limitation of Logistic Regression is that it assumes a linear relationship between the input variables and the target variable. More advanced machine learning models may improve prediction performance for complex datasets.

## Repository Contents

- Assignment-2.py
- README.md
- requirements.txt
- .gitignore
- confusion_matrix.png
- output.png

Dataset Required (Not Included)

- Telco-Customer-Churn.csv

