from src.data_loader import load_data
from src.data_cleaning import clean_data
from src.data_quality import (
    summarize_missing_values, 
    count_missing_rows, 
    count_duplicates, 
    summarize_target, 
    calculate_complete_rate, 
    count_joint_missing,
    get_duplicated_groups,
    count_duplicated_rows,
    count_duplicated_groups,
    summarize_duplicated_groups,
    largest_duplicated_group)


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
    print(get_duplicated_groups(df_clean))
    print("Duplicated Rows count:", count_duplicated_rows(df_clean))
    print("Total Rows in Duplicate Groups:", count_duplicated_groups(df_clean))
    print("Largest Duplicated Group:", largest_duplicated_group(df_clean))
    print(summarize_duplicated_groups(df_clean))

if __name__ == "__main__":
    main()