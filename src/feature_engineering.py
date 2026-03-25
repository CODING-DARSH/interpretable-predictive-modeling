import pandas as pd


def feature_engineer():

    df = pd.read_csv("../data/processed/clean_data.csv")

    # Drop columns that won't help models
    drop_cols = [
        "PROP_ID",
        "ADDRESS",
        "PROP_NAME",
        "CONTACT_COMPANY_NAME",
        "EXPIRY_DATE",
        "MIN_PRICE",
        "MAX_PRICE"
    ]

    df = df.drop(columns=drop_cols, errors="ignore")

    # Fill missing numeric values
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill missing categorical values
    cat_cols = df.select_dtypes(include=["object"]).columns
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    # Convert categorical columns using one-hot encoding
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    df.to_csv("../data/processed/features.csv", index=False)

    print("Feature engineering completed")


if __name__ == "__main__":
    feature_engineer()