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