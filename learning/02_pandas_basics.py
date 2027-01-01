import pandas as pd
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=2)

X = dataset.data.features
y = dataset.data.targets 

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