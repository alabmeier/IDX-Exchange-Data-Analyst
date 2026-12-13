import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:,.2f}".format)

# =============================================================================
# CONFIG
# =============================================================================
COUNTY = "Los Angeles"
START_DATE = "2024-01-01"
LISTINGS_FILE = "listings_flagged.csv"
SOLD_FILE = "sold_flagged.csv"
TOP_N = 5
MIN_CITY_SALES = 100     # ignore cities with fewer clean sales than this
MAX_CLOSE_PRICE = None


def header(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load(path, date_col):
    """Read a flagged file, keep January 2024 onward, and remove repeated listing keys."""
    df = pd.read_csv(path, low_memory=False)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col] >= START_DATE].drop_duplicates("ListingKey", keep="last")
    df["YrMo"] = df[date_col].dt.strftime("%Y-%m")
    return df


def money(x):
    return f"${x:,.0f}"


# =============================================================================
# RUN
# =============================================================================
folder_path = input("Enter the path to the folder containing the CSV files: ")
out_folder = os.path.join(folder_path, "report_" + COUNTY.lower().replace(" ", "_"))   # e.g. report_alameda
os.makedirs(out_folder, exist_ok=True)

listings_all = load(os.path.join(folder_path, LISTINGS_FILE), "ListingContractDate")
sold_all = load(os.path.join(folder_path, SOLD_FILE), "CloseDate")

listings = listings_all[listings_all["CountyOrParish"] == COUNTY]
sold = sold_all[sold_all["CountyOrParish"] == COUNTY].copy()
# Highest prices before any exclusion, so you can check them (shown in the data check below)
price_cols = [c for c in ["ListingKey", "CloseDate", "ClosePrice", "ListPrice", "ListAgentFullName", "ListOfficeName",
                          "any_outlier_flag", "invalid_value_flag"] if c in sold.columns]
top_prices = sold.nlargest(5, "ClosePrice")[price_cols]

# Leave impossible records out of counts and volume (a price ratio outside 50-150%, etc.)
if "invalid_value_flag" in sold.columns:
    bad = sold["invalid_value_flag"].astype(bool)
    print(f"Sales with impossible values excluded from counts and volume: {int(bad.sum()):,}")
    sold = sold[~bad]
if MAX_CLOSE_PRICE:
    too_big = sold["ClosePrice"] > MAX_CLOSE_PRICE
    print(f"Sales above {MAX_CLOSE_PRICE:,} excluded: {int(too_big.sum()):,}")
    sold = sold[~too_big]

sold["ListAgentFullName"] = sold["ListAgentFullName"].astype("string").str.strip()
sold["ListOfficeName"] = sold["ListOfficeName"].astype("string").str.strip()
sold["AgentOffice"] = sold["ListAgentFullName"] + " (" + sold["ListOfficeName"] + ")"

clean = sold[~sold["any_outlier_flag"].astype(bool)]            # outlier-free rows for medians and averages
clean_all = sold_all[~sold_all["any_outlier_flag"].astype(bool)]
print(f"{COUNTY}: {len(sold):,} closed sales and {len(listings):,} new listings since {START_DATE}")

# Latest month in the sold data
latest = sold["CloseDate"].max().to_period("M")
latest_str, prior_str = str(latest), str(latest - 12)
print(f"Latest month: {latest_str}")

# ---- Monthly table ----
monthly = pd.DataFrame({
    "ClosedSales": sold.groupby("YrMo").size(),
    "SalesVolume": sold.groupby("YrMo")["ClosePrice"].sum(),
    "NewListings": listings.groupby("YrMo").size(),
    "MedianClosePrice": clean.groupby("YrMo")["ClosePrice"].median(),
    "AvgDaysOnMarket": clean.groupby("YrMo")["DaysOnMarket"].mean(),
    "MedianPricePerSqFt": clean.groupby("YrMo")["PricePerSqFt"].median(),
    "AvgCloseToOriginal": clean.groupby("YrMo")["Close_to_Original_List_Ratio"].mean(),
    "AvgCloseToList": clean.groupby("YrMo")["PriceRatio"].mean(),
}).sort_index()
monthly = monthly[monthly.index <= latest_str]       # drop any listing dates after the last sale month
monthly.to_csv(os.path.join(out_folder, "monthly_metrics.csv"))

lines = []   # everything written to the fact sheet file


def show(text=""):
    print(text)
    lines.append(text)


def yoy(col):
    now, before = monthly.loc[latest_str, col], monthly.loc[prior_str, col] if prior_str in monthly.index else None
    change = (now / before - 1) * 100 if before else None
    return now, before, change


# =============================================================================
# 0. DATA CHECK
# =============================================================================
header("0. DATA CHECK")
year = lambda df: df["YrMo"].str[:4]
county_blank = sold_all["CountyOrParish"].isna() | sold_all["CountyOrParish"].isin(["Unknown", ""])
check = pd.DataFrame({
    "Sold_Statewide": sold_all.groupby(year(sold_all)).size(),
    "Sold_County": sold.groupby(year(sold)).size(),
    "Sold_CountyBlank": sold_all[county_blank].groupby(year(sold_all[county_blank])).size(),
    "Listings_Statewide": listings_all.groupby(year(listings_all)).size(),
    "Listings_County": listings.groupby(year(listings)).size(),
}).fillna(0).astype(int)
show(check.to_string())
show("If county counts drop in a year but statewide counts do not, county values are missing or spelled differently.")
show("If both drop together, the source files for that period have fewer records.")
show("\nFive highest close prices in the county (before exclusions). Are these real sales?")
show(top_prices.to_string(index=False))
show("\nCounty closed sales and new listings by month:")
show(monthly[["ClosedSales", "NewListings"]].to_string())

# =============================================================================
# 1. MARKET OVERVIEW
# =============================================================================
header("1. MARKET OVERVIEW")
show(f"Median close price, {latest_str}: {money(monthly.loc[latest_str, 'MedianClosePrice'])}")
for col, label in [("MedianClosePrice", "Median price"), ("AvgDaysOnMarket", "Avg days on market")]:
    now, before, change = yoy(col)
    if change is not None:
        show(f"{label}: {now:,.1f} in {latest_str} vs {before:,.1f} in {prior_str} ({change:+.1f}% year over year)")
peak, low = monthly["MedianClosePrice"].idxmax(), monthly["MedianClosePrice"].idxmin()
show(f"Highest monthly median price: {peak} ({money(monthly.loc[peak, 'MedianClosePrice'])}); "
     f"lowest: {low} ({money(monthly.loc[low, 'MedianClosePrice'])})")
state_median, state_dom = clean_all["ClosePrice"].median(), clean_all["DaysOnMarket"].mean()
show(f"{COUNTY} median price {money(clean['ClosePrice'].median())} vs California {money(state_median)} "
     f"({clean['ClosePrice'].median() / state_median:.2f}x); avg days on market {clean['DaysOnMarket'].mean():.1f} "
     f"vs {state_dom:.1f} statewide")

# =============================================================================
# 2. PRICING TRENDS
# =============================================================================
header("2. PRICING TRENDS")
for col, label in [("MedianPricePerSqFt", "Median price per sq ft"),
                   ("AvgCloseToOriginal", "Avg close-to-original-list ratio"),
                   ("AvgCloseToList", "Avg close-to-list ratio")]:
    now, before, change = yoy(col)
    fmt = "{:,.3f}" if "Ratio" in label or "ratio" in label else "{:,.0f}"
    if change is not None:
        show(f"{label}: {fmt.format(now)} in {latest_str} vs {fmt.format(before)} in {prior_str} ({change:+.1f}%)")
eligible = clean[clean["ListPrice"] > 0]
show(f"Share of sales closing above list price: {(eligible['ClosePrice'] > eligible['ListPrice']).mean():.1%}; "
     f"below list: {(eligible['ClosePrice'] < eligible['ListPrice']).mean():.1%}")
by_type = (clean.groupby("PropertySubType")
           .agg(sales=("ClosePrice", "size"), median_price=("ClosePrice", "median"),
                median_ppsf=("PricePerSqFt", "median"), avg_dom=("DaysOnMarket", "mean"))
           .sort_values("sales", ascending=False).head(4))
show("\nBy property subtype (top 4 by sales):")
show(by_type.to_string())

# ---- Cities ----
# Note: in some MLS data the City field holds community names (e.g. Sherman Oaks), not only legal cities
city_data = clean.assign(
    City=clean["City"].astype("string").str.strip(),
    AboveList=(clean["ClosePrice"] > clean["ListPrice"]).where(clean["ListPrice"] > 0),
)
cities = (city_data.groupby("City")
          .agg(sales=("ClosePrice", "size"), median_price=("ClosePrice", "median"),
               median_ppsf=("PricePerSqFt", "median"), avg_dom=("DaysOnMarket", "mean"),
               above_list_pct=("AboveList", "mean")))
cities["above_list_pct"] = cities["above_list_pct"] * 100
cities = cities[(cities["sales"] >= MIN_CITY_SALES) & ~cities.index.isin(["Unknown", ""])]
cities.sort_values("median_price", ascending=False).to_csv(os.path.join(out_folder, "cities.csv"))
show(f"\nTop {TOP_N} cities by median close price ({MIN_CITY_SALES}+ sales; {len(cities)} cities qualify):")
show(cities.sort_values("median_price", ascending=False).head(TOP_N).to_string())
show(f"\nTop {TOP_N} cities by number of sales:")
show(cities.sort_values("sales", ascending=False).head(TOP_N).to_string())
show(f"\nTop {TOP_N} most affordable cities by median close price:")
show(cities.sort_values("median_price").head(TOP_N).to_string())

# =============================================================================
# 3. MARKET ACTIVITY
# =============================================================================
header("3. MARKET ACTIVITY")
for col, label in [("NewListings", "New listings"), ("ClosedSales", "Closed sales"), ("SalesVolume", "Sales volume")]:
    now, before, change = yoy(col)
    if change is not None:
        shown = money if col == "SalesVolume" else "{:,.0f}".format
        show(f"{label}: {shown(now)} in {latest_str} vs {shown(before)} in {prior_str} ({change:+.1f}%)")
by_year = pd.DataFrame({"NewListings": listings.groupby(listings["YrMo"].str[:4]).size(),
                        "ClosedSales": sold.groupby(sold["YrMo"].str[:4]).size(),
                        "SalesVolume": sold.groupby(sold["YrMo"].str[:4])["ClosePrice"].sum()})
show("\nBy year (the latest year may be partial):")
show(by_year.to_string())
ratio = monthly["ClosedSales"].sum() / monthly["NewListings"].sum()
show(f"\nClosed sales per new listing since {START_DATE}: {ratio:.2f}")

# =============================================================================
# 4. COMPETITIVE LANDSCAPE
# =============================================================================
header("4. COMPETITIVE LANDSCAPE")
for label, col in [("agents", "AgentOffice"), ("offices", "ListOfficeName")]:
    top = (sold.groupby(col).agg(volume=("ClosePrice", "sum"), units=("ClosePrice", "size"))
           .sort_values("volume", ascending=False).head(TOP_N))
    top["share_of_volume"] = top["volume"] / sold["ClosePrice"].sum() * 100
    show(f"\nTop {TOP_N} listing {label} by sales volume:")
    show(top.to_string())
office_vol = sold.groupby("ListOfficeName")["ClosePrice"].sum().sort_values(ascending=False)
show(f"\nTop 10 offices hold {office_vol.head(10).sum() / office_vol.sum():.1%} of sales volume "
     f"({len(office_vol):,} offices in total)")

# =============================================================================
# CHARTS FOR THE REPORT
# =============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
ax1.plot(monthly.index, monthly["MedianClosePrice"] / 1e6, color="#1f6f8b", linewidth=2)
ax1.set_ylabel("Median close price ($M)")
ax1.set_title(f"{COUNTY} County: Median Close Price and Days on Market")
ax2.plot(monthly.index, monthly["AvgDaysOnMarket"], color="#c0504d", linewidth=2)
ax2.set_ylabel("Avg days on market")
ax2.set_xticks(monthly.index[::3])
ax2.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(os.path.join(out_folder, "chart_price_and_dom.png"), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(monthly.index, monthly["NewListings"], label="New listings", color="#1f6f8b", linewidth=2)
ax.plot(monthly.index, monthly["ClosedSales"], label="Closed sales", color="#c0504d", linewidth=2)
ax.set_title(f"{COUNTY} County: New Listings vs. Closed Sales")
ax.set_xticks(monthly.index[::3])
ax.tick_params(axis="x", rotation=45)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(out_folder, "chart_listings_vs_sales.png"), dpi=200)
plt.close(fig)

with open(os.path.join(out_folder, "fact_sheet.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

header("DONE")
print(f"Saved to {out_folder}: fact_sheet.txt, monthly_metrics.csv, chart_price_and_dom.png, chart_listings_vs_sales.png")