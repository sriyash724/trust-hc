#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List
from typing import Optional

import math



# ============ CONFIG ============
SUPPLY_CSV = "supply_data.csv"
USAGE_CSV  = "usage_data.csv"
# =================================

def _find_count_column(df: pd.DataFrame, candidates: List[str]) -> str:
    """Pick the first existing column name from candidates (case sensitive)."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of the expected count columns found: {candidates}. "
                   f"Available columns: {list(df.columns)}")

def _ensure_columns(df: pd.DataFrame, required: List[str]) -> None:
    """Ensure required columns exist; if missing, create as NA."""
    for col in required:
        if col not in df.columns:
            df[col] = pd.NA

def _clean_code(col: pd.Series) -> pd.Series:
    """Return a string-typed, NA-free series of codes (trimmed, no empty)."""
    return (
        col.dropna()
           .astype(str)
           .str.strip()
           .replace({"nan": ""})
           .loc[lambda s: s.ne("")]
    )

def _load_supply_usage(
    supply_path: str = SUPPLY_CSV,
    usage_path: str = USAGE_CSV
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load, normalize, and return (sup, dem) with columns:
      DATE (datetime64[D]), HOSP_GROUP_CODE (str), DEP_GROUP_CODE (str), ITEM (str), COUNT (int)
    """

    # --- read raw as strings to avoid accidental type inference ---
    sup_raw = pd.read_csv(supply_path, dtype=str)
    dem_raw = pd.read_csv(usage_path, dtype=str)

    # --- ensure core columns exist even if source is imperfect ---
    core_cols = ["DATE", "HOSP_GROUP_CODE", "DEP_GROUP_CODE", "ITEM"]
    _ensure_columns(sup_raw, core_cols)
    _ensure_columns(dem_raw, core_cols)

    # --- detect count columns (some files vary) ---
    sup_count_col = _find_count_column(sup_raw, ["COUNT", "SUPPLY_COUNT", "QTY", "Quantity"])
    dem_count_col = _find_count_column(dem_raw, ["USED_COUNT", "DEMAND_COUNT", "USAGE_COUNT", "QTY_USED", "QTY"])

    # --- standardize schema ---
    sup = sup_raw.rename(columns={sup_count_col: "COUNT_RAW"})
    dem = dem_raw.rename(columns={dem_count_col: "COUNT_RAW"})

    # --- clean counts and dates ---
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # COUNT: handle "1,234", blanks -> 0, ensure int
        df["COUNT"] = (
            df["COUNT_RAW"]
              .astype(str)
              .str.replace(",", "", regex=False)
              .str.strip()
              .replace({"": "0"})
        )
        df["COUNT"] = pd.to_numeric(df["COUNT"], errors="coerce").fillna(0).astype(int)

        # DATE: parse to midnight UTC-naive daily; drop invalid
        df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce").dt.normalize()
        df = df.dropna(subset=["DATE"])

        # keep only needed columns
        keep = ["DATE", "HOSP_GROUP_CODE", "DEP_GROUP_CODE", "ITEM", "COUNT"]
        for col in keep:
            if col not in df.columns:
                df[col] = pd.NA
        return df[keep]

    sup = _clean(sup)
    dem = _clean(dem)

    # normalize codes to strings (we'll re-apply in pickers too)
    for c in ["HOSP_GROUP_CODE", "DEP_GROUP_CODE", "ITEM"]:
        sup[c] = _clean_code(sup[c])
        dem[c] = _clean_code(dem[c])

    # Drop any rows emptied by cleaning step (rare)
    sup = sup.dropna(subset=["HOSP_GROUP_CODE", "DEP_GROUP_CODE", "ITEM"])
    dem = dem.dropna(subset=["HOSP_GROUP_CODE", "DEP_GROUP_CODE", "ITEM"])

    return sup, dem

# Load once, globally (so helper functions can use them)
sup, dem = _load_supply_usage()

# ---------- Choice helpers ----------
def get_hospitals() -> List[str]:
    s = _clean_code(sup["HOSP_GROUP_CODE"])
    d = _clean_code(dem["HOSP_GROUP_CODE"])
    return sorted(set(s) | set(d), key=str)

def get_departments(hospital: str) -> List[str]:
    h = str(hospital)
    s_mask = _clean_code(sup["HOSP_GROUP_CODE"]).eq(h)
    d_mask = _clean_code(dem["HOSP_GROUP_CODE"]).eq(h)
    s = _clean_code(sup.loc[s_mask, "DEP_GROUP_CODE"])
    d = _clean_code(dem.loc[d_mask, "DEP_GROUP_CODE"])
    return sorted(set(s) | set(d), key=str)

def get_items(hospital: str, department: str) -> List[str]:
    h = str(hospital)
    dep = str(department)

    s_mask = _clean_code(sup["HOSP_GROUP_CODE"]).eq(h) & _clean_code(sup["DEP_GROUP_CODE"]).eq(dep)
    d_mask = _clean_code(dem["HOSP_GROUP_CODE"]).eq(h) & _clean_code(dem["DEP_GROUP_CODE"]).eq(dep)

    s = _clean_code(sup.loc[s_mask, "ITEM"])
    d = _clean_code(dem.loc[d_mask, "ITEM"])
    return sorted(set(s) | set(d), key=str)

# ---------- Time series builder ----------
def get_daily_series(hospital: str, department: str, item: str, freq: str = "D") -> pd.DataFrame:
    """Return a DataFrame indexed by date with columns ['Supply', 'Demand'] for the chosen H/D/I."""

    h = str(hospital); dep = str(department); it = str(item)

    sup_ser = (
        sup.loc[
            _clean_code(sup["HOSP_GROUP_CODE"]).eq(h) &
            _clean_code(sup["DEP_GROUP_CODE"]).eq(dep) &
            _clean_code(sup["ITEM"]).eq(it),
            ["DATE", "COUNT"]
        ].groupby("DATE")["COUNT"].sum().sort_index()
    )

    dem_ser = (
        dem.loc[
            _clean_code(dem["HOSP_GROUP_CODE"]).eq(h) &
            _clean_code(dem["DEP_GROUP_CODE"]).eq(dep) &
            _clean_code(dem["ITEM"]).eq(it),
            ["DATE", "COUNT"]
        ].groupby("DATE")["COUNT"].sum().sort_index()
    )

    if sup_ser.empty and dem_ser.empty:
        return pd.DataFrame(columns=["Supply", "Demand"])

    min_d = min(
        sup_ser.index.min() if not sup_ser.empty else dem_ser.index.min(),
        dem_ser.index.min() if not dem_ser.empty else sup_ser.index.min(),
    )
    max_d = max(
        sup_ser.index.max() if not sup_ser.empty else dem_ser.index.max(),
        dem_ser.index.max() if not dem_ser.empty else sup_ser.index.max(),
    )

    idx = pd.date_range(min_d, max_d, freq=freq)
    sup_ser = sup_ser.reindex(idx, fill_value=0)
    dem_ser = dem_ser.reindex(idx, fill_value=0)

    df = pd.DataFrame({"Supply": sup_ser, "Demand": dem_ser})
    df.index.name = "Date"
    return df

# ---------- Plotter ----------
# def plot_supply_demand_by_date(hospital: str, department: str, item: str, rolling_days: int | None = None) -> pd.DataFrame:
#     df = get_daily_series(hospital, department, item)
#     if df.empty:
#         print("No dated records found for this selection.")
#         return df

#     title = f"{hospital} — {department} — {item} : Daily Supply vs Demand"

#     remaining = max(int(df["Supply"].sum() - df["Demand"].sum()), 0)
#     hist_avg = float(df["Demand"].mean()) if not df["Demand"].empty else 0.0

#     # build plotting frame (raw or smoothed)
#     if rolling_days and rolling_days > 1:
#         df_plot = df.rolling(int(rolling_days), min_periods=1).mean()
#         subtitle = f" (rolling {int(rolling_days)}d avg)"
#     else:
#         df_plot = df
#         subtitle = ""

#     # ---- forecast BEFORE graph ----
#     try:
#         win = int(input("\nRolling window for avg demand (blank for none, e.g., 7): ").strip() or 0)
#     except ValueError:
#         win = 0
#     roll_avg = df["Demand"].rolling(win, min_periods=1).mean().iloc[-1] if win > 1 else None

#     print(f"\nRemaining supply: {remaining} units")
#     if roll_avg is not None:
#         print(f"Historical avg demand: {hist_avg:.2f} units/day | {win}-day avg: {roll_avg:.2f}")
#     else:
#         print(f"Historical avg demand: {hist_avg:.2f} units/day")

#     default_rate = (roll_avg if roll_avg is not None else hist_avg)
#     try:
#         inp = input(f"Enter expected future daily demand (blank = {default_rate:.2f}): ").strip()
#         future_rate = float(inp) if inp else float(default_rate)
#     except ValueError:
#         future_rate = float(default_rate)

#     if future_rate <= 0:
#         print("Future demand rate is zero or invalid; cannot estimate run-out.")
#     else:
#         days_to_out = (remaining / future_rate) if future_rate > 0 else float("inf")
#         days_to_out_ceil = math.ceil(days_to_out) if math.isfinite(days_to_out) else 0
#         runout_date = (df.index[-1] + pd.Timedelta(days=days_to_out_ceil)) if math.isfinite(days_to_out) else None

#         print("\n--- Stockout Forecast ---")
#         print(f"Future demand rate: {future_rate:.2f} units/day")
#         if math.isfinite(days_to_out):
#             print(f"Estimated days to stockout: {days_to_out:.1f} (~{days_to_out_ceil} days)")
#             print(f"Projected stockout date: {runout_date.date()}")
#         else:
#             print("Estimated days to stockout: ∞ (no consumption)")

#     # ---- plot AFTER forecast prompts ----
#     plt.figure()
#     plt.plot(df_plot.index, df_plot["Supply"], label="Supply")
#     plt.plot(df_plot.index, df_plot["Demand"], label="Demand")
#     plt.title(title + subtitle)
#     plt.xlabel("Date")
#     plt.ylabel("Units per day")
#     plt.legend()
#     plt.tight_layout()
#     plt.show()

#     print(f"Total Supply: {int(df['Supply'].sum())}  |  Total Demand: {int(df['Demand'].sum())}")
#     return df

def plot_supply_demand_by_date(
    hospital: str,
    department: str,
    item: str,
    rolling_days: int | None = None
    #rolling_days: Optional[int] = None

) -> pd.DataFrame:
    df = get_daily_series(hospital, department, item)
    if df.empty:
        print("No dated records found for this selection.")
        return df

    title = f"{hospital} — {department} — {item} : Daily Supply and Demand"

    # --- basic stats ---
    remaining = max(int(df["Supply"].sum() - df["Demand"].sum()), 0)
    hist_avg = float(df["Demand"].mean()) if not df["Demand"].empty else 0.0

    # --- optional smoothing for the main supply/demand plot ---
    if rolling_days and rolling_days > 1:
        df_plot = df.rolling(int(rolling_days), min_periods=1).mean()
        subtitle = f" (rolling {int(rolling_days)}d avg)"
    else:
        df_plot = df
        subtitle = ""

    # ================== FORECAST PROMPTS (existing logic) ==================
    try:
        win = int(input("\nRolling window for avg demand (blank for none, e.g., 7): ").strip() or 0)
    except ValueError:
        win = 0

    roll_avg = df["Demand"].rolling(win, min_periods=1).mean().iloc[-1] if win > 1 else None

    print(f"\nRemaining supply: {remaining} units")
    if roll_avg is not None:
        print(f"Historical avg demand: {hist_avg:.2f} units/day | {win}-day avg: {roll_avg:.2f}")
    else:
        print(f"Historical avg demand: {hist_avg:.2f} units/day")

    default_rate = (roll_avg if roll_avg is not None else hist_avg)
    try:
        inp = input(f"Enter expected future daily demand (blank = {default_rate:.2f}): ").strip()
        future_rate = float(inp) if inp else float(default_rate)
    except ValueError:
        future_rate = float(default_rate)

    if future_rate <= 0:
        print("Future demand rate is zero or invalid; cannot estimate run-out.")
    else:
        days_to_out = (remaining / future_rate) if future_rate > 0 else float("inf")
        days_to_out_ceil = math.ceil(days_to_out) if math.isfinite(days_to_out) else 0
        runout_date = (df.index[-1] + pd.Timedelta(days=days_to_out_ceil)) if math.isfinite(days_to_out) else None

        print("\n--- Stockout Forecast ---")
        print(f"Future demand rate: {future_rate:.2f} units/day")
        if math.isfinite(days_to_out):
            print(f"Estimated days to stockout: {days_to_out:.1f} (~{days_to_out_ceil} days)")
            print(f"Projected stockout date: {runout_date.date()}")
        else:
            print("Estimated days to stockout: ∞ (no consumption)")

    # ================== MAIN SUPPLY/DEMAND PLOT (existing) ==================
    plt.figure()
    plt.plot(df_plot.index, df_plot["Supply"], label="Supply")
    plt.plot(df_plot.index, df_plot["Demand"], label="Demand")
    plt.title(title + subtitle)
    plt.xlabel("Date")
    plt.ylabel("Units per day")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ================== NEW: INVENTORY & COVERAGE METRICS ==================
    # Inventory over time = cumulative supply - cumulative demand
    df["CumSupply"] = df["Supply"].cumsum()
    df["CumDemand"] = df["Demand"].cumsum()
    df["Inventory"] = df["CumSupply"] - df["CumDemand"]

    # ---------- Feature 1: 7-day coverage per day ----------
    window_7 = 7
    # For the first 7 days we just leave coverage as NaN (your requirement:
    # "for first seven days you just plot"). After that, use 7d rolling avg.
    demand_avg_7 = df["Demand"].rolling(window_7, min_periods=window_7).mean()
    coverage_7 = df["Inventory"] / demand_avg_7.replace(0, np.nan)

    plt.figure()
    plt.plot(df.index, coverage_7, label="Days of cover (7-day avg)")
    plt.title(f"{hospital} — {department} — {item} : Coverage using 7-day avg demand")
    plt.xlabel("Date")
    plt.ylabel("Days of cover")
    plt.axhline(0, linestyle="--")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ---------- Feature 2: user-chosen window coverage & last-day view ----------
    try:
        cov_win_input = input(
            "\nWindow (days) for days-of-cover calculation "
            "(blank to skip extra coverage graph): "
        ).strip()
        cov_win = int(cov_win_input) if cov_win_input else 0
    except ValueError:
        cov_win = 0

    if cov_win and cov_win > 0:
        demand_avg_w = df["Demand"].rolling(cov_win, min_periods=cov_win).mean()



# ---------- Simple CLI ----------
def run_cli():
    hospitals = get_hospitals()
    if not hospitals:
        raise RuntimeError("No hospitals found after cleaning. Check your CSVs and column names.")

    print("\nHospitals:")
    for i, h in enumerate(hospitals, 1):
        print(f"{i}. {h}")
    h = hospitals[int(input("\nPick hospital index: ").strip()) - 1]

    departments = get_departments(h)
    if not departments:
        raise RuntimeError(f"No departments found for hospital {h}.")

    print(f"\nDepartments in {h}:")
    for i, d in enumerate(departments, 1):
        print(f"{i}. {d}")
    d = departments[int(input("\nPick department index: ").strip()) - 1]

    items = get_items(h, d)
    if not items:
        raise RuntimeError(f"No items found for {h} / {d}.")
    

    print(f"\nItems in {h} / {d}:")
    for i, it in enumerate(items, 1):
        print(f"{i}. {it}")
    it = items[int(input("\nPick item index: ").strip()) - 1]

    # Optional: set a rolling window (e.g., 7 for weekly smoothing)
    use_rolling = input("\nRolling average days (blank for none, e.g., 7): ").strip()
    rolling_days = int(use_rolling) if use_rolling else None

    plot_supply_demand_by_date(h, d, it, rolling_days=rolling_days)







