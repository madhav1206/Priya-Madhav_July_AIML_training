import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r"C:\Users\chill\Downloads\me\heart.csv")

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nInfo:")
print(df.info())

print("\nSummary:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include="object").columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Filling:")
print(df.isnull().sum())

print("\nDuplicates Before:", df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicates After:", df.duplicated().sum())

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("\nData Types:")
print(df.dtypes)

binary_cols = [col for col in cat_cols if df[col].nunique() == 2]

for col in binary_cols:
    df[col] = df[col].astype("category").cat.codes

remaining_cols = [col for col in cat_cols if col not in binary_cols]

df = pd.get_dummies(df, columns=remaining_cols, drop_first=True)

scaler = StandardScaler()

numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

skew = df.skew(numeric_only=True)

print("\nSkewness:")
print(skew)

for col in skew.index:
    if abs(skew[col]) > 1:
        df[col] = np.log1p(df[col] - df[col].min() + 1)

print("\nFinal Shape:", df.shape)
print(df.head())

df.to_csv(r"C:\Users\chill\Downloads\me\cleaned_heart.csv", index=False)

print("\nPreprocessing Completed Successfully!")
print("Cleaned dataset saved as cleaned_heart.csv")