import operator
import os

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:,.2f}".format)

# =============================================================================
# CONFIG
# =============================================================================
LISTINGS_FILE = "listings_features.csv"
SOLD_FILE = "sold_features.csv"

# Every field here gets an outlier flag column and a before/after comparison...
IQR_FIELDS = ["ClosePrice", "LivingArea", "DaysOnMarket", "PricePerSqFt", "PriceRatio",
              "Close_to_Original_List_Ratio"]
# ...but only these decide which rows are left out of the filtered dataset
FILTER_FIELDS = ["ClosePrice", "LivingArea", "DaysOnMarket"]

IQR_MULT = 1.5       # standard IQR fence
EXTREME_MULT = 3.0   # "extreme" fence, for the second tier

# Price ratios outside this range are treated as data errors (e.g. an OriginalListPrice
# typed as $5 produces a ratio of 100,000%). A home that closes at under half or over
# 150% of its list price is not a normal sale. Widen the range if you disagree.
RATIO_COLS = ["Close_to_Original_List_Ratio", "PriceRatio"]
RATIO_MIN = 0.5
RATIO_MAX = 1.5

# Tier 1 business rules: a value matching one of these is always invalid
BUSINESS_RULES = [
    ("ClosePrice", "<=", 0),
    ("LivingArea", "<=", 0),
    ("DaysOnMarket", "<", 0),
    ("ListPrice", "<=", 0),
    ("OriginalListPrice", "<=", 0),
] + [(c, "<", RATIO_MIN) for c in RATIO_COLS] + [(c, ">", RATIO_MAX) for c in RATIO_COLS]
OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt}

# Valid California ZIP codes: 5 digits between these values (90001 to 96162)
ZIP_MIN = 90001
ZIP_MAX = 96162
DROP_INVALID_ZIP = False   # True = also leave rows with an invalid ZIP out of the filtered dataset

COUNTY_COL = "CountyOrParish"
TOP_COUNTIES = 10


def header(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def flag_outliers(df):
    """Add flag columns and return (flagged_df, table of IQR fences)."""
    df = df.copy()

    # ---- Tier 1: business rules ----
    invalid = pd.Series(False, index=df.index)
    ratio_rule = pd.Series(False, index=df.index)
    for col, op, threshold in BUSINESS_RULES:
        if col in df.columns:
            bad = OPS[op](pd.to_numeric(df[col], errors="coerce"), threshold)
            print(f"  Business rule {col} {op} {threshold}: {int(bad.sum()):,} rows")
            invalid |= bad
            if col in RATIO_COLS:
                ratio_rule |= bad
    df["invalid_value_flag"] = invalid
    df["ratio_rule_flag"] = ratio_rule      # rows with an impossible price ratio

    # ---- Tier 2: IQR flags ----
    fence_rows = []
    any_iqr = pd.Series(False, index=df.index)
    any_extreme = pd.Series(False, index=df.index)

    for col in IQR_FIELDS:
        if col not in df.columns or pd.to_numeric(df[col], errors="coerce").notna().sum() == 0:
            print(f"  {col}: not found or empty, skipped")
            continue
        values = pd.to_numeric(df[col], errors="coerce")

        # Quartiles come from rows that pass the business rules, so bad values can't distort them
        base = values[~invalid].dropna()
        q1, q3 = base.quantile(0.25), base.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - IQR_MULT * iqr, q3 + IQR_MULT * iqr
        x_lower, x_upper = q1 - EXTREME_MULT * iqr, q3 + EXTREME_MULT * iqr
        p99 = base.quantile(0.99)

        # Blanks and rule-breaking rows are never flagged here
        low = (values < lower) & ~invalid
        high = (values > upper) & ~invalid
        outlier = low | high
        extreme = ((values < x_lower) | (values > x_upper)) & ~invalid
        df[f"{col}_outlier_flag"] = outlier

        if col in FILTER_FIELDS:
            any_iqr |= outlier
            any_extreme |= extreme

        fence_rows.append({
            "Field": col, "Min": base.min(), "P01": base.quantile(0.01), "Q1": q1, "Q3": q3,
            "P99": p99, "Max": base.max(), "IQR": iqr, "Lower": lower, "Upper": upper,
            "Flagged_Low": int(low.sum()), "Flagged_High": int(high.sum()),
            "Pct_Flagged": outlier.mean() * 100,
            "Extreme_Flagged": int(extreme.sum()),
            "Above_P99": int((values > p99).sum()),   # percentile check to compare with the IQR flags
            "Used_For_Filter": col in FILTER_FIELDS,
        })

    df["extreme_outlier_flag"] = any_extreme
    df["any_outlier_flag"] = invalid | any_iqr
    return df, pd.DataFrame(fence_rows)


def add_zip5(df, name, reports_folder):
    """Zip5 holds only valid California ZIP codes (anything else is blank); invalid ones are flagged."""
    if "PostalCode" not in df.columns:
        print("  PostalCode not found: ZIP check skipped")
        df["Zip5"] = None
        df["invalid_zip_flag"] = False
        return df

    raw = df["PostalCode"].astype(str).str.strip()
    raw = raw.where(df["PostalCode"].notna() & (raw != ""))          # blanks stay blank

    # 5 digits, optionally followed by +4 (95123-4567) or a stray ".0" (95123.0)
    zip5 = raw.str.extract(r"^(\d{5})(?:[-\s]?\d{4})?(?:\.0)?$", expand=False)
    in_range = pd.to_numeric(zip5, errors="coerce").between(ZIP_MIN, ZIP_MAX)
    df["Zip5"] = zip5.where(in_range)
    df["invalid_zip_flag"] = raw.notna() & df["Zip5"].isna()

    print(f"  ZIP codes valid: {int(df['Zip5'].notna().sum()):,} | missing: {int(raw.isna().sum()):,} "
          f"| invalid: {int(df['invalid_zip_flag'].sum()):,}")
    bad_values = raw[df["invalid_zip_flag"]].value_counts().head(25).rename_axis("PostalCode").reset_index(name="rows")
    if len(bad_values):
        print("  Most common invalid ZIP values:")
        print(bad_values.to_string(index=False))
    bad_values.to_csv(os.path.join(reports_folder, f"{name.lower()}_invalid_zip_values.csv"), index=False)
    return df


def compare(before, after):
    """Median and mean of each field before vs. after filtering."""
    rows = []
    for col in IQR_FIELDS:
        if col in before.columns and pd.to_numeric(before[col], errors="coerce").notna().any():
            b = pd.to_numeric(before[col], errors="coerce")
            a = pd.to_numeric(after[col], errors="coerce")
            rows.append({
                "Field": col,
                "Median_Before": b.median(), "Median_After": a.median(),
                "Median_Change_Pct": (a.median() / b.median() - 1) * 100,
                "Mean_Before": b.mean(), "Mean_After": a.mean(),
                "Mean_Change_Pct": (a.mean() / b.mean() - 1) * 100,
            })
    return pd.DataFrame(rows).set_index("Field")


def written_comparison(name, before, after, table):
    """Plain-English summary of what filtering did to dataset size and the key values."""
    removed = len(before) - len(after)
    lines = [
        f"{name.upper()}",
        f"Dataset size: {len(before):,} rows before filtering and {len(after):,} after. "
        f"{removed:,} rows ({removed / len(before):.1%}) failed a business rule or were IQR outliers on "
        f"{', '.join(FILTER_FIELDS)} and are left out of the filtered dataset. "
        f"They remain in {name.lower()}_flagged.csv.",
        "",
    ]
    for col, r in table.iterrows():
        lines.append(f"{col}: median {r['Median_Before']:,.2f} -> {r['Median_After']:,.2f} "
                     f"({r['Median_Change_Pct']:+.1f}%), mean {r['Mean_Before']:,.2f} -> "
                     f"{r['Mean_After']:,.2f} ({r['Mean_Change_Pct']:+.1f}%).")

    if "ClosePrice" in table.index:
        cp = table.loc["ClosePrice"]
        if abs(cp["Median_Change_Pct"]) < abs(cp["Mean_Change_Pct"]):
            lines += ["", "Interpretation: the ClosePrice median moved less than the mean. The median "
                      "depends on the middle of the distribution, while a small number of very expensive "
                      "homes pull the mean up, so removing them shifts the mean most. This is why "
                      "dashboards should report medians."]
        else:
            lines += ["", "Interpretation: the ClosePrice median moved at least as much as the mean, which is "
                      "unusual. Check whether the flagged rows are concentrated in one price range or "
                      "county before relying on the filtered dataset."]
    else:
        lines += ["", "ClosePrice is not populated in this dataset, so the price comparison is not available."]
    return lines


# =============================================================================
# RUN
# =============================================================================
folder_path = input("Enter the path to the folder containing the CSV files: ")
reports_folder = os.path.join(folder_path, "outlier_reports")
os.makedirs(reports_folder, exist_ok=True)

data = {
    "Listings": pd.read_csv(os.path.join(folder_path, LISTINGS_FILE), low_memory=False, dtype={"PostalCode": str}),
    "Sold": pd.read_csv(os.path.join(folder_path, SOLD_FILE), low_memory=False, dtype={"PostalCode": str}),
}

report_lines = ["WEEK 7 OUTLIER FILTERING - WRITTEN COMPARISON", ""]

for name, df in data.items():
    header(f"{name} - OUTLIER FLAGGING")
    print(f"Rows: {len(df):,}")

    # 1. Flag (nothing is deleted here)
    flagged, fences = flag_outliers(df)
    print("\nIQR fences (1.5 x IQR) alongside percentiles:")
    print(fences.to_string(index=False))
    fences.to_csv(os.path.join(reports_folder, f"{name.lower()}_iqr_fences.csv"), index=False)

    print(f"\nRows with invalid_value_flag:   {int(flagged['invalid_value_flag'].sum()):,}")
    print(f"Rows with extreme_outlier_flag: {int(flagged['extreme_outlier_flag'].sum()):,}")
    print(f"Rows with any_outlier_flag:     {int(flagged['any_outlier_flag'].sum()):,} "
          f"({flagged['any_outlier_flag'].mean() * 100:.1f}%)")

    # Audit the impossible price ratios (these caused spikes like a 16,000% month)
    ratio_cols = [c for c in RATIO_COLS if c in flagged.columns]
    ratio_rows = flagged[flagged["ratio_rule_flag"]]
    print(f"\nRows failing the price ratio rule ({RATIO_MIN:.0%} to {RATIO_MAX:.0%}): {len(ratio_rows):,}")
    if len(ratio_rows) and ratio_cols:
        show = [c for c in ["ListingKey", "CloseDate", "ClosePrice", "ListPrice", "OriginalListPrice"] + ratio_cols
                if c in ratio_rows.columns]
        ratio_rows = ratio_rows[show].sort_values(ratio_cols[0], ascending=False)
        print(ratio_rows.head(10).to_string(index=False))
        ratio_rows.to_csv(os.path.join(reports_folder, f"{name.lower()}_ratio_rule_rows.csv"), index=False)

    # ZIP check: Zip5 only ever contains valid California ZIP codes
    print("\nZIP code check:")
    flagged = add_zip5(flagged, name, reports_folder)
    if DROP_INVALID_ZIP:
        flagged["any_outlier_flag"] = flagged["any_outlier_flag"] | flagged["invalid_zip_flag"]

    # 2. Separate filtered analysis dataset (the full flagged dataset is kept as is)
    filtered = flagged[~flagged["any_outlier_flag"]]

    # 3. Compare before vs. after
    header(f"{name} - BEFORE vs. AFTER FILTERING")
    table = compare(flagged, filtered)
    print(f"Rows: {len(flagged):,} -> {len(filtered):,}\n")
    print(table.to_string())
    table.to_csv(os.path.join(reports_folder, f"{name.lower()}_before_after.csv"))

    lines = written_comparison(name, flagged, filtered, table)
    print()
    print("\n".join(lines))
    report_lines += lines + [""]

    # 4. Flag rate by county (a statewide IQR can over-flag expensive counties)
    if COUNTY_COL in flagged.columns:
        by_county = (flagged.groupby(COUNTY_COL)["any_outlier_flag"]
                     .agg(rows="size", flagged_pct="mean")
                     .sort_values("rows", ascending=False))
        by_county["flagged_pct"] = (by_county["flagged_pct"] * 100).round(1)
        by_county.to_csv(os.path.join(reports_folder, f"{name.lower()}_flag_rate_by_county.csv"))
        print(f"\nFlag rate by county (top {TOP_COUNTIES} by rows):")
        print(by_county.head(TOP_COUNTIES).to_string())

    # 5. Save both datasets
    flagged.to_csv(os.path.join(folder_path, f"{name.lower()}_flagged.csv"), index=False)
    filtered.to_csv(os.path.join(folder_path, f"{name.lower()}_filtered.csv"), index=False)
    print(f"\nSaved {name.lower()}_flagged.csv ({len(flagged):,} rows) and "
          f"{name.lower()}_filtered.csv ({len(filtered):,} rows)")

# =============================================================================
# WRITTEN COMPARISON
# =============================================================================
report_lines += [
    "Why flag instead of delete: luxury and distressed sales are real transactions that some "
    "analyses need, so every record stays in the flagged dataset.",
    "",
    f"Price ratio rule: ClosePrice / OriginalListPrice and ClosePrice / ListPrice outside "
    f"{RATIO_MIN:.0%}-{RATIO_MAX:.0%} are treated as data errors and excluded from the filtered dataset. "
    f"Rows excluded are listed in *_ratio_rule_rows.csv.",
    "",
    f"ZIP codes: Zip5 keeps only 5-digit California ZIP codes ({ZIP_MIN}-{ZIP_MAX}); other values are blank "
    f"and flagged in invalid_zip_flag. Invalid ZIPs {'are' if DROP_INVALID_ZIP else 'are not'} excluded from the "
    f"filtered dataset.",
    "",
    "Note: the IQR fences are calculated across the whole dataset, not per county. Expensive "
    "counties will have more sales above the ClosePrice upper fence than cheaper ones, so check "
    "the flag rate by county before using the filtered dataset for county comparisons.",
]
report_path = os.path.join(reports_folder, "outlier_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines) + "\n")
print(f"\nWritten comparison saved to {report_path}")