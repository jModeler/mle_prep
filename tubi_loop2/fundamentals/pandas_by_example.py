"""
Pandas by example (no AI).

Read, run, then retype each idiom from a blank file until reflexive.
    uv run --with numpy --with pandas python fundamentals/pandas_by_example.py

Sections:
  1. construct and inspect
  2. selection (.loc, .iloc, columns)
  3. filtering (boolean masks)
  4. missing data
  5. groupby and aggregation
  6. named aggregation and size
  7. merge, assign, map
  8. datetime (.dt accessor)
  9. categoricals
 10. cleaning (fillna, drop_duplicates, clip, outliers)

Uses the synthetic sessions data so the examples look like the real round.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "datasets"))
from make_dataset import make_sessions

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title):
    print(f"\n{'=' * 4} {title} {'=' * 4}")


df = make_sessions()

# 1. construct and inspect ----------------------------------------------------
section("1. construct and inspect")
print("shape:", df.shape)
print("columns:", list(df.columns))
print("dtypes:\n", df.dtypes)
print("head:\n", df.head(3))
print("numeric describe:\n", df[["title_runtime_min", "buffering_events"]].describe().round(2))

# 2. selection ----------------------------------------------------------------
section("2. selection")
# column selection
print("one column (Series):", type(df["device"]).__name__)
print("many columns (DataFrame):\n", df[["device", "genre"]].head(2))
# .loc is label-based, .iloc is position-based
print(".loc row 0, device:", df.loc[0, "device"])
print(".iloc first 2 rows, first 3 cols:\n", df.iloc[:2, :3])

# 3. filtering ----------------------------------------------------------------
section("3. filtering")
tv = df[df["device"] == "tv"]
print("tv sessions:", len(tv))
# combine conditions with & and | and parentheses
primetime_tv = df[(df["device"] == "tv") & (df["hour_of_day"].between(19, 23))]
print("primetime tv sessions:", len(primetime_tv))
# isin for membership
kids_or_comedy = df[df["genre"].isin(["kids", "comedy"])]
print("kids or comedy:", len(kids_or_comedy))

# 4. missing data -------------------------------------------------------------
section("4. missing data")
print("missing fraction (top 5):\n", df.isna().mean().sort_values(ascending=False).head(5))
# value_counts with dropna=False SHOWS the NaN bucket (easy to miss otherwise)
print("device values (incl NaN):\n", df["device"].value_counts(dropna=False))
print("target balance:\n", df["completed"].value_counts(normalize=True).round(3))

# 5. groupby and aggregation --------------------------------------------------
section("5. groupby and aggregation")
# completion rate by device: group, take the mean of the 0/1 target
rate_by_device = df.groupby("device")["completed"].mean().sort_values(ascending=False)
print("completion rate by device:\n", rate_by_device.round(3))
# multiple aggregations at once
agg = df.groupby("content_type")["title_runtime_min"].agg(["mean", "median", "count"])
print("runtime by content_type:\n", agg.round(1))

# 6. named aggregation and size ----------------------------------------------
section("6. named aggregation and size")
named = df.groupby("genre").agg(
    n_sessions=("session_id", "size"),
    completion_rate=("completed", "mean"),
    avg_buffering=("buffering_events", "mean"),
).sort_values("completion_rate", ascending=False)
print(named.round(3))

# 7. merge, assign, map -------------------------------------------------------
section("7. merge, assign, map")
# build a small lookup and merge it on
genre_tier = pd.DataFrame({
    "genre": ["kids", "comedy", "action", "drama", "documentary", "horror"],
    "tier": ["A", "A", "B", "B", "C", "C"],
})
merged = df.merge(genre_tier, on="genre", how="left")
print("merged tier counts:\n", merged["tier"].value_counts(dropna=False))
# assign adds columns without mutating in place; map recodes a column
df2 = df.assign(
    is_long=lambda d: d["title_runtime_min"] > 90,
    device_short=lambda d: d["device"].map({"tv": "T", "mobile": "M", "web": "W", "tablet": "B"}),
)
print("is_long rate:", df2["is_long"].mean().round(3))

# 8. datetime -----------------------------------------------------------------
section("8. datetime")
df["timestamp"] = pd.to_datetime(df["timestamp"])
print("min/max time:", df["timestamp"].min(), "->", df["timestamp"].max())
print("sessions by weekday:\n", df["timestamp"].dt.day_name().value_counts())
# a time-based split point: train on earlier, test on later
cutoff = df["timestamp"].quantile(0.8)
print("time cutoff (80th pct):", cutoff)

# 9. categoricals -------------------------------------------------------------
section("9. categoricals")
# converting to category saves memory and signals intent
df["device_cat"] = df["device"].astype("category")
print("category dtype:", df["device_cat"].dtype)
print("categories:", list(df["device_cat"].cat.categories))

# 10. cleaning ----------------------------------------------------------------
section("10. cleaning")
raw_rows = len(df)
clean = df.drop_duplicates()
print("dropped duplicates:", raw_rows - len(clean))
# impute: median for numeric, a sentinel/most-frequent for categorical
clean = clean.assign(
    buffering_events=clean["buffering_events"].fillna(clean["buffering_events"].median()),
    device=clean["device"].fillna("unknown"),
)
# clip the junk 99999 runtime outliers to a sane max
clean = clean.assign(title_runtime_min=clean["title_runtime_min"].clip(upper=240))
print("max runtime after clip:", clean["title_runtime_min"].max())
print("missing after clean:\n", clean[["buffering_events", "device"]].isna().sum())

print("\nall sections ran.")

# ---------------------------------------------------------------------------
# NOW YOU TRY (no AI, from a blank file, timed)
# ---------------------------------------------------------------------------
# 1. Print row count, dtypes, per-column missing fraction and the target
#    balance for a freshly generated frame.  Target 6 min.
# 2. Compute completion rate by (device, content_type) pair, sorted, using a
#    groupby on two keys.  Target 8 min.
# 3. Produce a clean modeling frame: drop duplicates, parse the timestamp,
#    clip runtime outliers, impute missing device/genre/buffering. For each
#    step, write a one-line comment on what it risks (bias, leakage, info loss).
