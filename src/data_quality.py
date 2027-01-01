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
    missing_rows = df.isna().any(axis=1).sum()
    return missing_rows

def count_duplicates(df):
    duplicates = df.duplicated().sum()
    return duplicates

def get_duplicated_rows(df):
    duplicated_rows = df[df.duplicated()]
    return duplicated_rows

def summarize_target(df):
    target_summary = df['income'].value_counts()
    return target_summary

def count_complete_rows(df):
    missing_rows = df.isna().any(axis=1)
    count_complete = (~missing_rows).sum()
    return count_complete

def calculate_complete_rate(df):
    complete_rows = count_complete_rows(df)
    rate = complete_rows / len(df) * 100
    return rate

def count_joint_missing(df, col1, col2):
    joint_missing_count = df[df[col1].isna() & df[col2].isna()].shape[0]
    return joint_missing_count