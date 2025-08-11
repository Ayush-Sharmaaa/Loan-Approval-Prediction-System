import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#Load Dataset
df = pd.read_csv("loan_data.csv")  
print(df.head())

#Drop Unnecessary Column and Missing Data
df.drop("Loan_ID", axis=1, inplace=True)
df.dropna(inplace=True)      #drop rows with any missing values

#Encode Categorical Variables
label_cols = ['Gender', 'Married', 'Education', 'Loan_Status']

encoder = LabelEncoder()
for col in label_cols:
    df[col] = encoder.fit_transform(df[col])


#Visualize with matplotlib

# Income Distribution
plt.hist(df['ApplicantIncome'], bins=30, color='skyblue', edgecolor='black')
plt.title("Applicant Income Distribution")
plt.xlabel("Income")
plt.ylabel("Frequency")
plt.show()

# Loan Amount Distribution
plt.hist(df['LoanAmount'], bins=30, color='orange', edgecolor='black')
plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Frequency")
plt.show()

# Approval Count by Credit History
approved = df[df['Loan_Status'] == 1]['Credit_History']
not_approved = df[df['Loan_Status'] == 0]['Credit_History']

plt.hist([approved, not_approved], label=['Approved', 'Not Approved'], bins=3, edgecolor='black')
plt.legend()
plt.title("Loan Status by Credit History")
plt.xlabel("Credit History (1 = Good, 0 = Bad)")
plt.ylabel("Number of Applicants")
plt.show()

#Split Data
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Normalize Numerical Columns
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


#Train Models and Evaluation
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\n{name} Accuracy: {acc:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print("Classification Report:\n", classification_report(y_test, preds))


new_app = pd.DataFrame({
    'Gender': [1],            # Male
    'Married': [1],           # Yes
    'Education': [0],         # Graduate
    'ApplicantIncome': [6000],
    'LoanAmount': [120],
    'Credit_History': [1]
})

new_app_scaled = scaler.transform(new_app)
pred = models["Random Forest"].predict(new_app_scaled)
print("Loan Approval Prediction:", "Approved" if pred[0] == 1 else "Not Approved")