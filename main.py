from src.data_loader import load_data
from src.data_cleaning import clean_data
from src.data_quality import (
    summarize_missing_values, 
    count_missing_rows, 
    count_duplicates, 
    get_duplicated_rows, 
    summarize_target, 
    calculate_complete_rate, 
    count_joint_missing)


def main():
    """
    Main function to execute the data cleaning and quality assessment pipeline.
    """
    df = load_data()

    print("\n--- Original Dataset ---")
    print("Shape:", df.shape)
    print(summarize_missing_values(df))
    print(summarize_target(df))

    df_clean = clean_data(df)

    print("\n--- Cleaned Dataset ---")
    print("Shape:", df_clean.shape)
    print(summarize_missing_values(df_clean))
    print(summarize_target(df_clean))

    print("\n--- Data Quality ---")
    print("Missing Rows:", count_missing_rows(df_clean))
    print("Duplicate Rows:", count_duplicates(df_clean))
    print("Complete Rate:", calculate_complete_rate(df_clean), "%")
    print("Joint Missing Values:", count_joint_missing(df_clean, "occupation", "workclass"))

    print("\n--- Duplicated Rows ---")
    print(get_duplicated_rows(df_clean).head())

if __name__ == "__main__":
    main()