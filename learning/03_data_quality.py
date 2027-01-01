import pandas as pd
from ucimlrepo import fetch_ucirepo


dataset = fetch_ucirepo(id=2)

X = dataset.data.features 
y = dataset.data.targets 

df = pd.concat([X, y], axis=1) # Concatenate the features and targets of the dataset along the columns (axis=1), axis = 0 is along the rows.

# Data Quality Assessment
# Completeness: Check for missing values in the dataset
# Consistency: Check for values that have same meaning are represented differently in the dataset
# Validity: Check for values that are outside the expected range or format
# Accuracy: Check for values that are incorrect or inconsistent with other data sources
# Uniqueness: Check for duplicate rows in the dataset

# Missing values can be represented as NaN, None, pd.NA, black, Unknown, etc. 
# ? and Unknown can be not detected as missing values by pandas.

print(df.isna().head()) # Check for missing values in the dataset

missing_counts = df.isna().sum() # Count the number of missing values in each column of the dataset

print(missing_counts)

# df.isna().sum() = df.isna().sum(axis=0) It sums up the number of missing values in each column.
# df.isna().sum(axis=1) It sums up the number of missing values in each row.

missing_rates = missing_counts / len(df) * 100 # Calculate the missing rates of each column in the dataset

print(missing_rates)

# missing_rates = df.isna().mean() * 100 Alternative ways to write the above line of code.

missing_summary = pd.DataFrame({      # Summary for the two results using a dictionary to create a DataFrame.
    "missing counts": missing_counts,
    "missing rates": missing_rates 
}) 

print(missing_summary)

missing_summary_highest = missing_summary.sort_values( # Sorting by highest missing rates in descending order.
    by = "missing rates",
    ascending = False
)

print(missing_summary_highest)

print("Work class categories:", df['workclass'].unique()) # Show the unique values of the workclass feature
print("Occupation categories:", df['occupation'].unique()) # Show the unique values of the occupation feature
print("Native country categories:", df['native-country'].unique()) # Show the unique values of the native-country feature
print("Income:", df['income'].unique()) # Show the unique values of the income feature

# Structure of valu returned by df.isna() is a DataFrame and the shape of it is same as the shape of df.
# df.isna().sum(axis=0) and df.isna().sum(axis=1) are diffrent by how they sum up the missing values.
# df.isna().mean() can be used to calculate the missing rates of each column as they are the sum of number ofmissing values in each column divided by the total number of rows in the dataset.
# The reason why we check the rate of missing rates as well as number of missing values is that we could figure out which features to fill the values or completely ignore it.