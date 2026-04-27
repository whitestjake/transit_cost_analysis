
"""
NTD Data Cleaning & Operating Cost Per Rider Model
====================================================
Targets: DDOT (50119), SMART (50031), QLine (50141)
Sources:
  - 2024_Agency_Information_250922.xlsx
  - 2024_TS2_1_Service_Data_and_Operating_Expenses_Time_Series_by_Mode.xlsx
  - 2024_TS2_2_Service_Data_and_Operating_Expenses_Time_Series_by_System.xlsx
  - fare_revenues.csv
"""
 
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import warnings
import os
warnings.filterwarnings('ignore')



def main():

    # ── CONFIG ────────────────────────────────────────────────────────────────────
    
    BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR    = os.path.join(BASE_DIR, "..", "data") + os.sep
    PLOTS_DIR   = os.path.join(BASE_DIR, "..", "plots") + os.sep
    CLEANED_DIR = os.path.join(BASE_DIR, "..", "cleaned data") + os.sep
    YEAR_COLS = [str(y) for y in range(2015, 2025)]   # columns present in TS2 files
    
    # Agencies of interest  (NTD ID : label)
    TARGET_IDS = {
        50119: "DDOT",
        50031: "SMART",
        50141: "QLine",
    }
    
    # Midwest peer agencies for benchmarking  (NTD ID : label)
    PEER_IDS = {
        20008: "NYC MTA",
        30019: "Chicago CTA",
        40022: "Cleveland RTA",
        21028: "Pittsburgh PAT",
        50033: "Grand Rapids Rapid",
        50036: "Lansing CATA",
        50040: "Ann Arbor TheRide",
        # density-comparable low-density rail metros
        50008: "Minneapolis Metro Transit",
        30004: "Denver RTD",
        40056: "Salt Lake City UTA",
        30006: "Portland TriMet",
    }
    
    ALL_IDS = {**TARGET_IDS, **PEER_IDS}
    
    # Mode codes we care about (per NTD data dictionary)
    MODES_KEEP = {
        "MB": "Motor Bus",
        "RB": "Bus Rapid Transit",
        "LR": "Light Rail",
        "CR": "Commuter Rail",
        "HR": "Heavy Rail",
        "SR": "Streetcar",
        "DR": "Demand Response",   # included for completeness but flagged
    }

    # ── STEP 1: LOAD AGENCY INFO ──────────────────────────────────────────────────
    
    print("Loading agency information...")
    agency = pd.read_excel(f"{DATA_DIR}2024 Agency Information_250922.xlsx")

    # Standardise column names (strip whitespace)
    agency.columns = agency.columns.str.strip()
    
    # Filter to Michigan full reporters + our peer agencies
    mi_full = agency[
        (agency["State"] == "MI") &
        (agency["Reporter Type"].isin(["Full Reporter"]))
    ][["NTD ID", "Agency Name", "City", "State", "UZA Name",
    "Service Area Pop", "Density", "Reporter Type"]].copy()
    
    peers = agency[agency["NTD ID"].isin(PEER_IDS.keys())][
        ["NTD ID", "Agency Name", "City", "State", "UZA Name",
        "Service Area Pop", "Density", "Reporter Type"]
    ].copy()
    
    agency_clean = pd.concat([mi_full, peers], ignore_index=True)
    agency_clean = agency_clean.drop_duplicates(subset="NTD ID")
    
    # Attach readable label for targets
    agency_clean["label"] = agency_clean["NTD ID"].map(ALL_IDS).fillna(
        agency_clean["Agency Name"].str[:30]
    )
    
    print(f"  Agency rows kept: {len(agency_clean)}")
    print(f"  Michigan full reporters: {len(mi_full)}")
    print(f"  Peer agencies: {len(peers)}")

    # ── STEP 2: HELPER — melt TS2 wide sheet to long ─────────────────────────────
    
    def load_ts2_sheet(filepath, sheet_name, value_name):
        """
        Load one sheet from a TS2 file.
        Each sheet is wide: metadata cols + one col per year (2015–2024).
        Returns a long dataframe with columns:
            ntd_id, year, mode (if present), type_of_service, <value_name>
        """
        df = pd.read_excel(filepath, sheet_name=sheet_name)
    
        # Identify which year columns are actually present
        present_years = [c for c in YEAR_COLS if c in df.columns]
    
        # Identify metadata columns (everything that isn't a year)
        meta_cols = [c for c in df.columns if c not in present_years]
    
        # Melt to long format
        long = df.melt(
            id_vars=meta_cols,
            value_vars=present_years,
            var_name="year",
            value_name=value_name,
        )
        long["year"] = long["year"].astype(int)
    
        # Standardise key column names
        rename_map = {
            "NTD ID": "ntd_id",
            "Agency Name": "agency_name",
            "State": "state",
            "City": "city",
            "Mode": "mode",
            "Type of Service": "type_of_service",
            "Mode_Status": "mode_status",
        }
        long = long.rename(columns={k: v for k, v in rename_map.items() if k in long.columns})
    
        # Keep only Operating rows (exclude Separate/Capital entries)
        if "mode_status" in long.columns:
            long = long[long["mode_status"] == "Operating"]
    
        return long
    
    # ── STEP 3: LOAD TS2.1 (BY MODE) — pull 4 key sheets ─────────────────────────
    
    print("\nLoading TS2.1 (by mode)...")
    
    ts21_path = f"{DATA_DIR}2024 TS2.1 Service Data and Operating Expenses Time Series by Mode.xlsx"
    
    # Sheet → metric name mapping
    ts21_sheets = {
        "OpExp Total": "opex_total",
        "Fares":       "fare_revenue",
        "UPT":         "upt",          # unlinked passenger trips (ridership)
        "VRM":         "vrm",          # vehicle revenue miles
        "VRH":         "vrh",          # vehicle revenue hours
        "PMT":         "pmt",          # passenger miles traveled
    }
    
    ts21_frames = {}
    for sheet, metric in ts21_sheets.items():
        df = load_ts2_sheet(ts21_path, sheet, metric)
        ts21_frames[metric] = df
        print(f"  {sheet}: {len(df)} rows")
    
    # Join all metrics on common keys
    join_keys = ["ntd_id", "year", "mode", "type_of_service"]
    # Not all sheets have mode — use intersection of available cols
    base = ts21_frames["opex_total"].copy()
    for metric, df in ts21_frames.items():
        if metric == "opex_total":
            continue
        cols_to_add = join_keys + [metric]
        cols_available = [c for c in cols_to_add if c in df.columns]
        base = base.merge(
            df[cols_available].drop_duplicates(),
            on=[c for c in join_keys if c in df.columns],
            how="left",
        )
    
    ts21_long = base.copy()
    print(f"  TS2.1 joined shape: {ts21_long.shape}")
    

    # ── STEP 4: LOAD TS2.2 (BY SYSTEM — no mode breakdown) ───────────────────────
    
    print("\nLoading TS2.2 (by system)...")
    
    ts22_path = f"{DATA_DIR}2024 TS2.2 Service Data and Operating Expenses Time Series by System.xlsx"
    
    ts22_sheets = {
        "OpExp Total": "opex_total",
        "Fares":       "fare_revenue",
        "UPT":         "upt",
        "VRM":         "vrm",
        "VRH":         "vrh",
        "PMT":         "pmt",
    }
    
    ts22_frames = {}
    for sheet, metric in ts22_sheets.items():
        df = load_ts2_sheet(ts22_path, sheet, metric)
        ts22_frames[metric] = df
        print(f"  {sheet}: {len(df)} rows")
    
    sys_join_keys = ["ntd_id", "year"]
    base22 = ts22_frames["opex_total"].copy()
    for metric, df in ts22_frames.items():
        if metric == "opex_total":
            continue
        cols_to_add = sys_join_keys + [metric]
        cols_available = [c for c in cols_to_add if c in df.columns]
        base22 = base22.merge(
            df[cols_available].drop_duplicates(),
            on=sys_join_keys,
            how="left",
        )
    
    ts22_long = base22.copy()
    print(f"  TS2.2 joined shape: {ts22_long.shape}")


    # ── STEP 5: LOAD FARE REVENUE CSV (supplementary) ────────────────────────────
    
    print("\nLoading fare revenue CSV...")
    fares_csv = pd.read_csv(f"{DATA_DIR}fare revenues.csv")
    
    # Keep only operations rows (not capital)
    fares_ops = fares_csv[
        fares_csv["fund_expenditure_type"] == "Funds Expended on Operations"
    ].copy()
    
    fares_ops = fares_ops.rename(columns={
        "ntd_id": "ntd_id",
        "report_year": "year",
        "fares_and_other_directly": "fare_farebox",   # actual farebox
        "total": "total_funding",
    })
    
    fares_ops = fares_ops[["ntd_id", "year", "fare_farebox", "total_funding"]].copy()
    print(f"  Fare ops rows: {len(fares_ops)}")

    # ── STEP 6: CLEANING ─────────────────────────────────────────────────────────
    
    print("\nCleaning data...")
    
    def clean_ts2(df, id_col="ntd_id"):
        """Apply standard cleaning rules from pre-analysis plan."""
        df = df.copy()
    
        # 1. Remove rows where opex=0 AND ridership>0  (reporting error)
        if "opex_total" in df.columns and "upt" in df.columns:
            bad_mask = (df["opex_total"] == 0) & (df["upt"] > 0)
            n_bad = bad_mask.sum()
            if n_bad:
                print(f"    Dropped {n_bad} rows where opex=0 and upt>0")
            df = df[~bad_mask]
    
        # 2. Flag average speed > 90 mph (likely reporting error)
        if "vrm" in df.columns and "vrh" in df.columns:
            df["avg_speed_mph"] = np.where(
                df["vrh"] > 0, df["vrm"] / df["vrh"], np.nan
            )
            df["speed_flag"] = df["avg_speed_mph"] > 90
            n_flagged = df["speed_flag"].sum()
            if n_flagged:
                print(f"    Flagged {n_flagged} rows with avg speed > 90 mph")
    
        # 3. Convert year to int
        df["year"] = df["year"].astype(int)
    
        # 4. Force numeric on cost/ridership columns
        numeric_cols = ["opex_total", "fare_revenue", "upt", "vrm", "vrh", "pmt"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    
        return df
    
    ts21_clean = clean_ts2(ts21_long)
    ts22_clean = clean_ts2(ts22_long)

    # ── STEP 7: FILTER TO TARGET + PEER AGENCIES ─────────────────────────────────
    
    print("\nFiltering to target and peer agencies...")
    
    # System-level (TS2.2) — primary for cost-per-rider model
    all_ids_list = list(ALL_IDS.keys())
    
    sys_df = ts22_clean[ts22_clean["ntd_id"].isin(all_ids_list)].copy()
    sys_df["label"] = sys_df["ntd_id"].map(ALL_IDS).fillna("Other")
    
    # Mode-level (TS2.1) — for DDOT/SMART mode breakdown
    mode_df = ts21_clean[ts21_clean["ntd_id"].isin(list(TARGET_IDS.keys()))].copy()
    mode_df["label"] = mode_df["ntd_id"].map(TARGET_IDS)
    
    # Filter to relevant modes only
    if "mode" in mode_df.columns:
        mode_df = mode_df[mode_df["mode"].isin(MODES_KEEP.keys())].copy()
        mode_df["mode_label"] = mode_df["mode"].map(MODES_KEEP)
    
    print(f"  System-level rows: {len(sys_df)}")
    print(f"  Mode-level rows (targets): {len(mode_df)}")

    # ── STEP 8: FEATURE ENGINEERING ──────────────────────────────────────────────
    
    print("\nEngineering cost features...")
    
    def engineer_features(df):
        """Compute key cost metrics per your pre-analysis plan."""
        df = df.copy()
    
        eps = 1e-6   # avoid divide-by-zero
    
        # Cost per unlinked passenger trip  (operating cost / ridership)
        df["cost_per_trip"] = np.where(
            df["upt"] > eps,
            df["opex_total"] / df["upt"],
            np.nan
        )
    
        # Farebox recovery ratio
        df["farebox_recovery"] = np.where(
            df["opex_total"] > eps,
            df["fare_revenue"] / df["opex_total"],
            np.nan
        )
    
        # Subsidy per trip  (what public pays beyond fares)
        df["subsidy_per_trip"] = np.where(
            df["upt"] > eps,
            (df["opex_total"] - df["fare_revenue"]) / df["upt"],
            np.nan
        )
    
        # Cost per vehicle revenue mile  (service efficiency)
        df["cost_per_vrm"] = np.where(
            df["vrm"] > eps,
            df["opex_total"] / df["vrm"],
            np.nan
        )
    
        # Cost per vehicle revenue hour  (labor intensity proxy)
        df["cost_per_vrh"] = np.where(
            df["vrh"] > eps,
            df["opex_total"] / df["vrh"],
            np.nan
        )
    
        # Cost per passenger mile  (true per-mile cost of transit)
        df["cost_per_pmt"] = np.where(
            df["pmt"] > eps,
            df["opex_total"] / df["pmt"],
            np.nan
        )
    
        # Average trip length in miles  (pmt / upt)
        df["avg_trip_miles"] = np.where(
            df["upt"] > eps,
            df["pmt"] / df["upt"],
            np.nan
        )
    
        # Passengers per vehicle revenue mile  (utilisation)
        df["pax_per_vrm"] = np.where(
            df["vrm"] > eps,
            df["upt"] / df["vrm"],
            np.nan
        )
    
        return df
    
    sys_df  = engineer_features(sys_df)
    mode_df = engineer_features(mode_df)
    
    # Sanity check — flag extreme cost_per_trip outliers (> 4 SD from group)
    grp_stats = sys_df.groupby("year")["cost_per_trip"].agg(["mean", "std"])
    sys_df = sys_df.merge(grp_stats, on="year", how="left")
    sys_df["cpt_zscore"] = (sys_df["cost_per_trip"] - sys_df["mean"]) / sys_df["std"]
    sys_df["outlier_flag"] = sys_df["cpt_zscore"].abs() > 4
    n_out = sys_df["outlier_flag"].sum()
    if n_out:
        print(f"  Outlier flag: {n_out} agency-year rows with cost_per_trip > 4 SD")
    sys_df = sys_df.drop(columns=["mean", "std"])
    
    # ── STEP 9: PRINT SUMMARY — DDOT & SMART ─────────────────────────────────────
    
    print("\n" + "=" * 65)
    print("DDOT & SMART — 2024 SYSTEM SUMMARY")
    print("=" * 65)
    
    targets_2024 = sys_df[
        (sys_df["ntd_id"].isin(TARGET_IDS.keys())) &
        (sys_df["year"] == 2024)
    ][["label", "opex_total", "fare_revenue", "upt", "vrm",
    "cost_per_trip", "farebox_recovery", "subsidy_per_trip",
    "cost_per_vrm", "cost_per_pmt"]].set_index("label")
    
    pd.set_option("display.float_format", "{:,.2f}".format)
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 120)
    print(targets_2024.T)

    # ── STEP 10: VISUALISATIONS ───────────────────────────────────────────────────
    
    print("\nGenerating plots...")
    
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f8f8",
        "axes.grid": True,
        "grid.color": "white",
        "grid.linewidth": 1.2,
        "font.size": 11,
    })
    
    COLORS = {
        "DDOT":                  "#1a6faf",
        "SMART":                 "#e07b39",
        "QLine":                 "#4caf50",
        "Chicago CTA":           "#888888",
        "Cleveland RTA":         "#aaaaaa",
        "Pittsburgh PAT":        "#bbbbbb",
        "Grand Rapids Rapid":    "#cccccc",
        "Lansing CATA":          "#dddddd",
        "Ann Arbor TheRide":     "#eeeeee",
    }
    
    # ── Plot 1: Cost per trip over time (DDOT vs SMART vs peers) ─────────────────
    
    fig, ax = plt.subplots(figsize=(11, 5))
    
    for label, grp in sys_df.groupby("label"):
        grp_sorted = grp.sort_values("year")
        lw = 2.5 if label in TARGET_IDS.values() else 1.0
        alpha = 1.0 if label in TARGET_IDS.values() else 0.4
        color = COLORS.get(label, "#999999")
        ax.plot(grp_sorted["year"], grp_sorted["cost_per_trip"],
                label=label, lw=lw, alpha=alpha, color=color, marker="o", ms=4)
    
    ax.set_title("Operating cost per unlinked passenger trip  (2015–2024)", fontsize=13, pad=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Cost per trip ($)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(fontsize=9, ncol=2)
    ax.set_xticks(range(2015, 2025))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot1_cost_per_trip_trend.png", dpi=150)
    plt.close()
    print("Saved: plot1_cost_per_trip_trend.png")

    # ── Plot 2: Farebox recovery — bar chart for 2024 ────────────────────────────
    
    df_2024 = sys_df[sys_df["year"] == 2024].dropna(subset=["farebox_recovery"])
    df_2024_sorted = df_2024.sort_values("farebox_recovery", ascending=True)
    
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [COLORS.get(l, "#bbbbbb") for l in df_2024_sorted["label"]]
    bars = ax.barh(df_2024_sorted["label"], df_2024_sorted["farebox_recovery"] * 100,
                color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(x=100, color="#cc3333", lw=1.5, ls="--", label="Break-even (100%)")
    ax.set_xlabel("Farebox recovery (%)")
    ax.set_title("Farebox recovery ratio by agency  (2024)", fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
    
    for bar, val in zip(bars, df_2024_sorted["farebox_recovery"] * 100):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9)
    
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot2_farebox_recovery_2024.png", dpi=150)
    plt.close()
    print("Saved: plot2_farebox_recovery_2024.png")
    
    # ── Plot 3: Stacked bar — cost components DDOT vs SMART 2024 ─────────────────
    # Uses TS2.1 OpEx sub-components: VO, VM, NVM, GA
    
    print("  Loading OpEx sub-components for stacked bar...")
    subcomp_sheets = {
        "OpExp VO":  "opex_vo",    # vehicle operations
        "OpExp VM":  "opex_vm",    # vehicle maintenance
        "OpExp NVM": "opex_nvm",   # non-vehicle maintenance
        "OpExp GA":  "opex_ga",    # general administration
    }
    
    subcomp_frames = []
    for sheet, metric in subcomp_sheets.items():
        df_s = load_ts2_sheet(ts21_path, sheet, metric)
        df_s = df_s[df_s["ntd_id"].isin(TARGET_IDS.keys())]
        subcomp_frames.append(df_s[["ntd_id", "year", metric]])
    
    # Merge sub-components
    sub = subcomp_frames[0]
    for sf in subcomp_frames[1:]:
        sub = sub.merge(sf, on=["ntd_id", "year"], how="outer")
    
    sub["label"] = sub["ntd_id"].map(TARGET_IDS)
    sub_2024 = sub[sub["year"] == 2024].dropna(subset=["label"])
    
    # Aggregate across modes to system total
    sub_2024_agg = sub_2024.groupby("label")[
        ["opex_vo", "opex_vm", "opex_nvm", "opex_ga"]
    ].sum().reset_index()
    
    # Get UPT for normalisation
    upt_2024 = sys_df[sys_df["year"] == 2024][["label", "upt"]].drop_duplicates()
    sub_2024_agg = sub_2024_agg.merge(upt_2024, on="label")
    
    for col in ["opex_vo", "opex_vm", "opex_nvm", "opex_ga"]:
        sub_2024_agg[col + "_per_trip"] = sub_2024_agg[col] / sub_2024_agg["upt"]
    
    comp_cols = ["opex_vo_per_trip", "opex_vm_per_trip", "opex_nvm_per_trip", "opex_ga_per_trip"]
    comp_labels = ["Vehicle operations", "Vehicle maintenance", "Non-vehicle maint.", "General admin"]
    comp_colors = ["#1a6faf", "#4caf50", "#e07b39", "#9c27b0"]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(sub_2024_agg))
    bottoms = np.zeros(len(sub_2024_agg))
    
    for col, label_c, color in zip(comp_cols, comp_labels, comp_colors):
        vals = sub_2024_agg[col].fillna(0).values
        ax.bar(x, vals, bottom=bottoms, label=label_c, color=color,
            edgecolor="white", linewidth=0.5)
        bottoms += vals
    
    ax.set_xticks(x)
    ax.set_xticklabels(sub_2024_agg["label"])
    ax.set_ylabel("Cost per unlinked trip ($)")
    ax.set_title("Operating cost composition per trip  (2024)", fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot3_cost_composition_2024.png", dpi=150)
    plt.close()
    print("Saved: plot3_cost_composition_2024.png")
    
    # ── Plot 4: Subsidy per trip over time ───────────────────────────────────────
    
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, grp in sys_df[sys_df["label"].isin(TARGET_IDS.values())].groupby("label"):
        grp_sorted = grp.sort_values("year")
        ax.plot(grp_sorted["year"], grp_sorted["subsidy_per_trip"],
                label=label, lw=2.5, color=COLORS.get(label, "#999"),
                marker="o", ms=5)
    
    ax.set_title("Public subsidy per rider  (2015–2024)", fontsize=13, pad=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Subsidy per trip ($)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.legend(fontsize=10)
    ax.set_xticks(range(2015, 2025))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot4_subsidy_per_trip.png", dpi=150)
    plt.close()
    print("Saved: plot4_subsidy_per_trip.png")
    
    # ── STEP 11: EXPORT CLEAN DATASETS ───────────────────────────────────────────
    
    print("\nExporting clean CSVs...")
    
    sys_df.to_csv(f"{CLEANED_DIR}ntd_system_clean.csv", index=False)
    mode_df.to_csv(f"{CLEANED_DIR}ntd_mode_clean.csv", index=False)
    sub_2024_agg.to_csv(f"{CLEANED_DIR}ntd_cost_components_2024.csv", index=False)
    
    print("  ntd_system_clean.csv     — full system-level time series, all agencies")
    print("  ntd_mode_clean.csv       — mode-level time series, DDOT/SMART/QLine only")
    print("  ntd_cost_components_2024 — cost sub-components for 2024 bar chart")
    
    print("\nDone. Files ready for next stage (Census ACS + LODES join).")


if __name__ == "__main__":
    main()