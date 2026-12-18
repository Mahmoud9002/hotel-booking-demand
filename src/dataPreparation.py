import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("./data/H2.csv")

print(df.shape)

print(df.head())

df.info()
df.describe().T[['min', 'max', 'mean', 'std']]
print(df.describe(df.head()))
"""

card_table = pd.DataFrame({
    "Column": df.columns,
    "Dtype": df.dtypes.values.astype(str),
    "Unique_Values": df.nunique().values,
    "Missing_Values": df.isna().sum().values,
    "Missing_%": (df.isna().mean() * 100).round(2).values,
})

# Show only categorical columns, sorted by highest cardinality
cat_table = card_table[card_table["Dtype"] == "object"].sort_values("Unique_Values", ascending=False)
print(cat_table.to_string(index=False))
print(df.columns.tolist())





print(df.isnull().sum())

print(df.duplicated().sum())
numeric_columns = df.select_dtypes(include='number').columns

categorical_columns = df.select_dtypes(include="category").columns
print("category columns: ", categorical_columns)
print("numerical columns: ", numeric_columns)

for column in numeric_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[
        (df[column] > upper_bound) |
        (df[column] < lower_bound)
        ]

    print(f"\nColumn: {column}")
    print("Lower bound:", lower_bound)
    print("Upper bound:", upper_bound)
    print("Number of potential outliers:", len(outliers))
"""

