import pandas as pd

def summarize_missing_values(df):
    """
    Summarize the missing values in each column of the DataFrame.
    """
    missing_counts = df.isna().sum()
    missing_rates = df.isna().mean() * 100

    summary = pd.DataFrame({
        "missing count": missing_counts,
        "missing rate": missing_rates
    })

    summary = summary.sort_values(
        by = "missing rate",
        ascending = False
    )

    return summary

def count_missing_rows(df):
    """
    Count the number of missing rows in the DataFrame.
    """
    missing_rows = df.isna().any(axis=1).sum()
    return missing_rows

def count_duplicates(df):
    """
    Count the number of duplicate rows in the DataFrame.
    """
    duplicates = df.duplicated().sum()
    return duplicates

def get_duplicated_rows(df):
    """
    Get all duplicate rows in the DataFrame.
    """
    duplicated_rows = df[df.duplicated(keep=False)]
    return duplicated_rows

def get_duplicated_groups(df):
    """
    Identify and group duplicate rows in the DataFrame with unique group numbers.
    """
    duplicated_rows = get_duplicated_rows(df).sort_values(
        by = df.columns.tolist()
    )
    duplicated_groups = duplicated_rows.groupby(
        by = df.columns.tolist(),
        dropna = False
    )
    duplicated_rows["duplicate_group"] = (
        duplicated_groups.ngroup() + 1
    )
    return duplicated_rows

def count_duplicated_rows(df):
    """
    Count the number of duplicated rows in the DataFrame.
    """
    duplicated_rows_count = get_duplicated_rows(df).shape[0]
    return duplicated_rows_count

def count_duplicated_groups(df):
    """
    Count the number of unique duplicated groups in the DataFrame.
    """
    duplicated_groups_count = get_duplicated_groups(df)["duplicate_group"].nunique()
    return duplicated_groups_count

def largest_duplicated_group(df):
    """
    Identify the largest duplicated group in the DataFrame
    """
    duplicated_groups = get_duplicated_groups(df)
    group_size = duplicated_groups["duplicate_group"].value_counts()
    largest_groups = group_size.loc[lambda x: x == group_size.max()]
    return largest_groups

def summarize_duplicated_groups(df):
    """
    Return the number of rows in each duplicate group as a pandas Series.
    """
    group_summary = get_duplicated_groups(df)["duplicate_group"].value_counts()
    return group_summary

def summarize_target(df):
    """
    Count how many times each category appears in the target variable.
    """
    target_summary = df['income'].value_counts()
    return target_summary

def count_complete_rows(df):
    """
    Count the number of complete rows in the DataFrame.
    """
    missing_rows = df.isna().any(axis=1)
    count_complete = (~missing_rows).sum()
    return count_complete

def calculate_complete_rate(df):
    """
    Calculate the rate of complete rows in the DataFrame.
    """
    complete_rows = count_complete_rows(df)
    rate = complete_rows / len(df) * 100
    return rate

def count_joint_missing(df, col1, col2):
    """
    Count the number of rows where both specified columns have missing values.
    """
    joint_missing_count = df[df[col1].isna() & df[col2].isna()].shape[0]
    return joint_missing_count