import pandas as pd

def clean_data(df):
    """
    Standardize missing values and inconsistent target labels.

    Args:
        df (pd.DataFrame): Original Adult Census Income dataset.
    
    Returns:
        pd.DataFrame: Cleaned dataset with standardized missing values and target labels.

    Notes:
        The original DataFrame is not modified.
    """

    # Preseve the original dataset.
    df_clean = df.copy()

    # Identify columns that have missing values or contain '?'.
    missing_columns = df_clean.columns[
        df_clean.isna().any()
        | (df_clean == '?').any()
    ].tolist() 

    # Replace ? with pd.NA in the columns that have ? as a missing value.
    df_clean[missing_columns] = (
        df_clean[missing_columns].replace('?', pd.NA)
    )

    # Replace the values into one consistent value for the income feature
    income_mapping = {
        "<=50K.": "<=50K",
        ">50K.": ">50K"
    }

    # Replace the values in the income feature using the mapping defined above
    df_clean["income"] = (
        df_clean["income"].replace(income_mapping)      
    )

    return df_clean