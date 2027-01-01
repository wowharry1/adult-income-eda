import pandas as pd
from ucimlrepo import fetch_ucirepo


# Fetching the dataset and assessing the data structure.
dataset = fetch_ucirepo(id=2)

print(type(dataset))

print(dataset.metadata)  # Show infos about the dataset
print(dataset.variables) # Show infos about the variables in the dataset

X = dataset.data.features # Get the features of the dataset
y = dataset.data.targets # Get the targets of the dataset

print(type(X))
print(type(y))

print(X.shape) # Show the shape of the features
print(y.shape) # Show the shape of the targets

print(X.head()) # Show the first 5 rows of the features
print(y.head()) # Show the first 5 rows of the targets

print(X.columns) # Show the names of the features
print(X.dtypes) # Show the data types of each features

# X represent the features of the dataset, while y represent the targets of the dataset.
# In X.shape, first value reprsents the number of samples and the second value represent the number of features.
# type(X) returns the type of X, while X.dtypes returns the data types of each feature in X.
# Numerical features in dataset are age, fnlwgt, education-num, capital-gain, capital-loss and hours-per-week.
# Categorical features in dataset are workclass, education, marital-status, occupation, relationship, race, sex and native-country.




# Series is a 1-dimensional data strucure in pandas that has index and its values. 
# DataFrame is a 2-dimensional data structure in pandas that has columns, rows of values and index.
# DataFrame is a collection of columns, where each column is a Series. 

age = X['age'] # Get the age feature from the dataset.

print(age.head())
print(type(age))
print(age.shape)

selected_features = X[['age', 'education-num', 'hours-per-week']] # Get the selected features from the dataset.

print(selected_features.head())
print(type(selected_features))
print(selected_features.shape)

# X['age'] returns a Series, while X[['age']] and X[['age', 'education-num']] returns a DataFrame.
# The difference between a Series and a DataFrame is that a Series is a 1-dimensional data structure, while a DataFrame is a 2-dimensional data structure.

# data.loc selects rows and columns by labels
# data.iloc selects rows and columns by integer position

print(X.loc[0]) # Select the first row (index 0) of the dataset
print(X.loc[0, 'age']) # Select the value of the age feature in the first row of the dataset

print(X.iloc[0]) # Select the first row of the dataset
print(X.iloc[0, 0]) # Select the value of the first feature in the first row of the dataset

# Labels and integer positions are different. For example, if the index of the first row is not 0 and there is no row with index 0, then X.loc[0] will return an error, while X.iloc[0] will return the first row of the dataset.
# loc is finding a vlaue by its label (i.e. the name of the row or column), while iloc is finding a value by its integer position (i.e. the position of the row or column in the dataset).


df = pd.concat([X, y], axis=1) # Concatenate the features and targets of the dataset along the columns (axis=1), axis = 0 is along the rows.

print(df.head())
print(df.shape)

# In pd.concat, axis = 0 means concatenating along the rows, while axis = 1 means concatenating along the columns.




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

print(missing_summary_highest)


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