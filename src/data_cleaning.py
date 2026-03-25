import pandas as pd

def clean_data():

    df = pd.read_excel("../data/raw/RE_Combined_Data.xlsx")

    df = df.drop_duplicates()

    df = df.dropna(subset=["PRICE", "CARPET_SQFT"])

    df = df[df["PRICE"] > 0]
    df = df[df["CARPET_SQFT"] > 0]

    cols_to_drop = [
        "PROP_ID",
        "ADDRESS",
        "PROP_NAME",
        "CONTACT_COMPANY_NAME",
        "EXPIRY_DATE"
    ]

    df = df.drop(columns=cols_to_drop, errors="ignore")

    df.to_csv("../data/processed/clean_data.csv", index=False)

    print("Cleaning completed")

if __name__ == "__main__":
    clean_data()