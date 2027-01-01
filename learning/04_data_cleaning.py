import pandas as pd
from ucimlrepo import fetch_ucirepo


dataset = fetch_ucirepo(id=2)

X = dataset.data.features 
y = dataset.data.targets 

df = pd.concat([X, y], axis=1)
missing_counts = df.isna().sum()

# Data Cleaning
# isna() did not detect ? and Unknown as missing values, so we need to replace them with NaN.
# Values such as <=50K and <=50K. are considered as same, so we need to replace them with a single value.

df_clean = df.copy() # Create a copy of the original dataset to not modify the original dataset.

unknown_counts = (df == '?').sum() # Count the number of ? in each column of the dataset

print(unknown_counts)

missing_comparison = pd.DataFrame({
    "Nan counts": missing_counts,
    "Question mark counts": unknown_counts,
    "Total missing counts": missing_counts + unknown_counts
})

print(missing_comparison)

missing_columns = [   # List of columns that have missing values
    "workclass", 
    "occupation", 
    "native-country"
] 

df_clean[missing_columns] = (                       # Replace ? with pd.NA in the columns that have ? as a missing value.
    df_clean[missing_columns].replace('?', pd.NA)
)

clean_missing_summary = pd.DataFrame({ 
    "missing counts": df_clean.isna().sum(),
    "missing rates": df_clean.isna().mean() * 100
})

print(
    clean_missing_summary.sort_values(
        by = "missing rates",
        ascending = False
    )
)

print(df_clean['income'].value_counts()) # Show the counts of each unique value in the income feature

# unique() returns the unique values of a feature
# nunique() returns the number of unique values of a feature
# value_counts() returns the counts of each unique value of a feature

income_mapping = {  # Replace the values into one consistent value for the income feature
    "<=50K.": "<=50K",
    ">50K.": ">50K"
}

df_clean["income"] = (
    df_clean["income"].replace(income_mapping)      # Replace the values in the income feature using the mapping defined above
)

print("unique:", df_clean['income'].unique())
print("value counts:", df_clean['income'].value_counts()) 

missing_rows = df_clean.isna().any(axis=1) # Check for rows that have any missing values in the dataset

print(missing_rows.head())
print(missing_rows.sum())

# any() returns True if any of the values in the row is True, while all() returns True if all of the values in the row are True.




# Duplicate Analysis
duplicate_counts = df_clean.duplicated().sum() # Count the number of duplicate rows in the dataset

print("Duplicate counts:", duplicate_counts)

duplicate_rows = df_clean[df_clean.duplicated()] # Get the duplicate rows in the dataset

print(duplicate_rows.head())

# Since there is no id that seperates each row in the dataset, we cannot determine whether they are truly duplicates or not.
# Therefore, we will keep all the rows in the dataset and not drop any duplicate rows at this stage.

nonmissing_rows = (df_clean.shape[0] - df_clean.isna().any(axis=1).sum()) # Count the number of non-missing rows in the dataset
# nonmissing_rows = (~df_clean.isna().any(axis=1)).sum() # Alternative way to calculate the number of non-missing rows in the dataset
nonmissing_rates = nonmissing_rows / df_clean.shape[0] * 100 # Calculate the rate of non-missing rows in the dataset

print("Non-missing rows:", nonmissing_rows)
print("Non-missing rates:", nonmissing_rates)


missing_occupation_workclass = (    # Count the number of rows that have missing values in both occupation and workclass features
    df_clean["occupation"].isna() 
    & df_clean["workclass"].isna()
).sum()  
print("Rows with missing values in both occupation and workclass:", missing_occupation_workclass)

print("Number of unique values in income for original dataset:", df["income"].nunique())
print("Number of unique values in income for cleaned dataset:", df_clean["income"].nunique())

# df_clean = df and df_clean = df.copy() are different as first one will modify the original dataset as df_clean is changed, while the second one will not modify the original dataset as df_clean is a copy of the original dataset.
# unique() returns the unique values of a feature, while value_counts() returns how many each unique values are in a feature.
# any() returns True if any of the values in the row is True, while all() returns True if all of the values in the row are True.
# Duplicate rows should not be dropped if the data does not specify if the rows are unique.