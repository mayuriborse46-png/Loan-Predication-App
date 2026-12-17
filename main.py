# Logistic Regression
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot
import joblib
df=pd.read_csv("loan.csv")
print(df.head())
print(df.info())
del df["Loan_ID"]
print(df.isnull().sum())

#handle missing values
num_cols=df.select_dtypes(include="number").columns
print(num_cols)

for i in df.columns:
    if df[i].dtype == "object":
        df[i] = df[i].fillna(df[i].mode()[0])
    else:
        df[i] = df[i].fillna(df[i].mean())

print(df.isnull().sum().sum())

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for i in df.columns:
    if df[i].dtype == "object":
        df[i] = le.fit_transform(df[i])
print(df.head())

# extract x and y
x = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000)

model = lr.fit(x_train, y_train)
# Save the trained model as a pickle file
joblib.dump(model, "Logistic_model.pkl")
print("Model saved as successfully")