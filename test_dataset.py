import pandas as pd

df = pd.read_csv("data-raw/scopus-deep-learning-2019-20.csv")

print("Rows:", len(df))
print("Columns:", df.columns.tolist())

print("\nFirst 5 keyword entries:")
print(df["Index Keywords"].head())