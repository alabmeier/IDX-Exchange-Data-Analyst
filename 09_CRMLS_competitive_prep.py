import os

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:,.0f}".format)

# =============================================================================
# CONFIG
# =============================================================================
SOLD_FILE = "sold_flagged.csv"
OUTPUT_FILE = "competitive_analysis_data.csv"
START_DATE = "2024-01-01"

ZIP_MIN, ZIP_MAX = 90001, 96162      # valid California ZIP codes


def header(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def zip5(series):
    """Valid California ZIP as text (95123.0 or 95123-4567 become 95123); anything else is blank."""
    z = series.astype(str).str.strip().str.extract(r"^(\d{5})(?:[-\s]?\d{4})?(?:\.0)?$", expand=False)
    return z.where(pd.to_numeric(z, errors="coerce").between(ZIP_MIN, ZIP_MAX))


def clean_text(series):
    """Trim spaces and turn empty strings into real blanks."""
    s = series.astype("string").str.strip()
    return s.where(s != "").astype(object)


# =============================================================================
# RUN
# =============================================================================
folder_path = input("Enter the path to the folder containing the CSV files: ")
sold = pd.read_csv(os.path.join(folder_path, SOLD_FILE), low_memory=False, dtype={"PostalCode": str})

header("BUILD COMPETITIVE ANALYSIS DATA")

needed = ["ListingKey", "CloseDate", "ClosePrice", "ListOfficeName"]
missing = [c for c in needed if c not in sold.columns]
if missing:
    raise SystemExit(f"Missing columns in {SOLD_FILE}: {missing}")

df = sold.copy()
df["CloseDate"] = pd.to_datetime(df["CloseDate"], errors="coerce")
df["ClosePrice"] = pd.to_numeric(df["ClosePrice"], errors="coerce")
df = df.dropna(subset=["CloseDate", "ClosePrice"])
df = df[df["CloseDate"] >= START_DATE]

before = len(df)
df = df.drop_duplicates("ListingKey", keep="last")        # repeated ListingKeys would double count sales
print(f"Sales from {START_DATE}: {len(df):,} ({before - len(df):,} repeated ListingKeys removed)")

# Agent name: use the full name column, or build it from first + last
if "ListAgentFullName" in df.columns:
    agent = clean_text(df["ListAgentFullName"])
else:
    agent = clean_text(df["ListAgentFirstName"].fillna("") + " " + df["ListAgentLastName"].fillna(""))
office = clean_text(df["ListOfficeName"])

# "Name (Office)" keeps two different agents with the same name apart
list_agent = agent.copy()
has_both = agent.notna() & office.notna()
list_agent[has_both] = agent[has_both] + " (" + office[has_both] + ")"

# "_Clean" columns are blank for outlier rows, so medians ignore them while volume and units still count every sale
keep = ~df["any_outlier_flag"].astype(bool) if "any_outlier_flag" in df.columns else pd.Series(True, index=df.index)

out = pd.DataFrame({
    "ListingKey": df["ListingKey"],
    "CloseDate": df["CloseDate"].dt.strftime("%Y-%m-%d"),
    "EventMonth": df["CloseDate"].dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d"),
    "YrMo": df["CloseDate"].dt.strftime("%Y-%m"),        # plain text month, a safe filter
    "IsClosedSale": 1,
    "ClosePrice": df["ClosePrice"],
    "ClosePrice_Clean": df["ClosePrice"].where(keep),
    "DaysOnMarket_Clean": pd.to_numeric(df["DaysOnMarket"], errors="coerce").where(keep) if "DaysOnMarket" in df.columns else None,
    "City": clean_text(df["City"]) if "City" in df.columns else None,
    "CountyOrParish": clean_text(df["CountyOrParish"]) if "CountyOrParish" in df.columns else None,
    "PostalCode": df["Zip5"] if "Zip5" in df.columns else zip5(df["PostalCode"]),
    "PropertySubType": clean_text(df["PropertySubType"]) if "PropertySubType" in df.columns else None,
    "ListAgent": list_agent,
    "ListOfficeName": office,
})
if "BuyerOfficeName" in df.columns:
    out["BuyerOfficeName"] = clean_text(df["BuyerOfficeName"])
out = out.sort_values("CloseDate").reset_index(drop=True)

# =============================================================================
# CHECKS (compare these with Tableau)
# =============================================================================
header("CHECKS")
print(f"Closed sales: {len(out):,} | latest close date: {out['CloseDate'].max()}")
print("The latest month may be incomplete and will look like a drop in the charts.\n")
print("Sales per month:")
print(out["YrMo"].value_counts().sort_index().to_string())

print(f"\nMissing agent: {out['ListAgent'].isna().sum():,} | missing office: {out['ListOfficeName'].isna().sum():,} "
      f"| missing/invalid ZIP: {out['PostalCode'].isna().sum():,} | missing city: {out['City'].isna().sum():,}")
print(f"Distinct agents: {out['ListAgent'].nunique():,} | distinct offices: {out['ListOfficeName'].nunique():,} "
      f"| distinct ZIP codes: {out['PostalCode'].nunique():,}")

for label, col in [("agents", "ListAgent"), ("offices", "ListOfficeName")]:
    top = (out.groupby(col).agg(volume=("ClosePrice", "sum"), units=("IsClosedSale", "sum"))
           .sort_values("volume", ascending=False).head(10))
    print(f"\nTop 10 {label} by sales volume (Tableau should match these):")
    print(top.to_string())

# =============================================================================
# SAVE
# =============================================================================
output_path = os.path.join(folder_path, OUTPUT_FILE)
out.to_csv(output_path, index=False)
print(f"\nSaved {output_path}: {len(out):,} rows, {out.shape[1]} columns")