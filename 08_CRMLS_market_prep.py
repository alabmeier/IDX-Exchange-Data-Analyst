import os

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# =============================================================================
# CONFIG
# =============================================================================
LISTINGS_FILE = "listings_flagged.csv"
SOLD_FILE = "sold_flagged.csv"
OUTPUT_FILE = "market_analysis_data.csv"

START_DATE = "2024-01-01"

# Descriptive columns carried onto every row (the ones used as filters)
FILTER_COLS = ["City", "CountyOrParish", "PostalCode", "PropertySubType"]
EXTRA_COLS = ["rate_30yr_fixed", "MLSAreaMajor", "SchoolDistrict"]   # carried only if present


def header(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


ZIP_MIN, ZIP_MAX = 90001, 96162      # valid California ZIP codes


def zip5(series):
    """Valid California ZIP as text (95123.0 or 95123-4567 become 95123); anything else is blank."""
    z = series.astype(str).str.strip().str.extract(r"^(\d{5})(?:[-\s]?\d{4})?(?:\.0)?$", expand=False)
    return z.where(pd.to_numeric(z, errors="coerce").between(ZIP_MIN, ZIP_MAX))


def build_rows(df, record_type, date_col):
    """One row per listing key for this record type, with the event date and month."""
    df = df.copy()
    df["EventDate"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["EventDate"])
    df = df[df["EventDate"] >= START_DATE]

    before = len(df)
    df = df.drop_duplicates("ListingKey", keep="last")      # repeated ListingKeys would double count
    print(f"{record_type}: {len(df):,} rows from {date_col} on/after {START_DATE} "
          f"({before - len(df):,} repeated ListingKeys removed)")

    out = pd.DataFrame({
        "RecordType": record_type,
        "ListingKey": df["ListingKey"],
        "EventDate": df["EventDate"].dt.strftime("%Y-%m-%d"),
        "EventMonth": df["EventDate"].dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d"),
        "IsNewListing": int(record_type == "New Listing"),
        "IsClosedSale": int(record_type == "Closed Sale"),
    })
    for col in FILTER_COLS:
        out[col] = df[col] if col in df.columns else None
    for col in EXTRA_COLS:
        if col in df.columns:
            out[col] = df[col]
    # Use the validated Zip5 column from the Week 7 file when it exists
    out["PostalCode"] = df["Zip5"] if "Zip5" in df.columns else zip5(out["PostalCode"])

    if record_type == "Closed Sale":
        # "_Clean" metrics are blank for outlier rows, so Tableau medians and averages
        # ignore them while the sale is still counted in Closed Sales.
        keep = ~df["any_outlier_flag"].astype(bool)
        out["ClosePrice"] = df["ClosePrice"]
        out["ClosePrice_Clean"] = df["ClosePrice"].where(keep)
        out["DaysOnMarket_Clean"] = df["DaysOnMarket"].where(keep)
        out["CloseToOriginalListRatio_Clean"] = df["Close_to_Original_List_Ratio"].where(keep)
        if "PricePerSqFt" in df.columns:
            out["PricePerSqFt_Clean"] = df["PricePerSqFt"].where(keep)

        # Above / at / below list price (clean sales that have both prices)
        out["ListPrice"] = df["ListPrice"]
        out["OriginalListPrice"] = df["OriginalListPrice"]
        close, listed = df["ClosePrice"], df["ListPrice"]
        eligible = keep & close.notna() & (listed > 0)
        result = pd.Series(pd.NA, index=df.index, dtype="object")
        result[eligible & (close > listed)] = "Above list"
        result[eligible & (close == listed)] = "At list"
        result[eligible & (close < listed)] = "Below list"
        out["ListResult"] = result
        # 1 = above list, 0 = not; blank when not eligible, so AVG() in Tableau = share sold above list
        out["AboveListFlag"] = (close > listed).astype(float).where(eligible)
    return out


# =============================================================================
# RUN
# =============================================================================
folder_path = input("Enter the path to the folder containing the CSV files: ")

listings = pd.read_csv(os.path.join(folder_path, LISTINGS_FILE), low_memory=False, dtype={"PostalCode": str})
sold = pd.read_csv(os.path.join(folder_path, SOLD_FILE), low_memory=False, dtype={"PostalCode": str})

header("BUILD TABLEAU DATA")
combined = pd.concat([
    build_rows(listings, "New Listing", "ListingContractDate"),
    build_rows(sold, "Closed Sale", "CloseDate"),
], ignore_index=True)

# Mix the two record types by date. Tableau guesses each column's type from the first rows it reads;
# if those rows are all listings, the sale-only columns (ClosePrice_Clean...) are blank and get guessed as text.
combined = combined.sort_values(["EventDate", "RecordType"]).reset_index(drop=True)

# =============================================================================
# CHECKS
# =============================================================================
header("CHECKS")
monthly = combined.pivot_table(index="EventMonth", columns="RecordType", values="ListingKey",
                               aggfunc="count", fill_value=0)
print("Rows per month:")
print(monthly.to_string())

last_month = combined["EventMonth"].max()
last_day = pd.to_datetime(combined.loc[combined["EventMonth"] == last_month, "EventDate"]).max()
print(f"\nLatest month: {last_month[:7]} (latest record on {last_day.date()}). "
      f"If that month isn't finished, it will look like a drop in the charts.")
print(f"Zip codes with a valid 5-digit code: {combined['PostalCode'].notna().mean():.1%}")
print(f"Missing City: {combined['City'].isna().sum():,} | Missing County: {combined['CountyOrParish'].isna().sum():,} "
      f"| Missing PropertySubType: {combined['PropertySubType'].isna().sum():,}")

# =============================================================================
# SAVE
# =============================================================================
output_path = os.path.join(folder_path, OUTPUT_FILE)
combined.to_csv(output_path, index=False)
print(f"\nSaved {output_path}: {len(combined):,} rows, {combined.shape[1]} columns")