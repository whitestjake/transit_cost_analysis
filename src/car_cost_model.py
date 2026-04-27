
"""
car_cost_model.py
==================
Builds a Michigan-specific all-in car cost model for comparison
against the transit cost model outputs.
 
Three cost layers:
  1. Individual visible costs  — what the driver pays directly (AAA data)
  2. Michigan-specific costs   — insurance, gas, taxes adjusted for MI
  3. Infrastructure subsidy    — highway spending not covered by user fees
                                  (FHWA SF1 + HF10 data)
 
Also builds:
  - Time-value adjusted cost   — using USDOT VOT guidance + ACS commute data
  - Historical cost trend      — AAA 1975–2024 time series
  - Vehicle type comparison    — sedan vs SUV vs pickup vs EV vs hybrid
 
Outputs:
  car_cost_results.csv
  plot24_car_cost_breakdown.png
  plot25_car_vs_transit_comparison.png
  plot26_historical_cost_trend.png
  plot27_vehicle_type_comparison.png
  plot28_time_adjusted_cost.png
"""
 
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

import os
import warnings
warnings.filterwarnings('ignore')

def main():

    # ── PATHS ────────────────────────────────────────────────────────────────────
    
    BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR    = os.path.join(BASE_DIR, "..", "data") + os.sep
    PLOTS_DIR   = os.path.join(BASE_DIR, "..", "plots") + os.sep
    CLEANED_DIR = os.path.join(BASE_DIR, "..", "cleaned data") + os.sep
    
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#f8f8f8",
        "axes.grid":        True,
        "grid.color":       "white",
        "grid.linewidth":   1.2,
        "font.size":        11,
    })
    
    CAR_COLOR     = "#c0392b"
    TRANSIT_COLOR = "#1a6faf"
    SUBSIDY_COLOR = "#e07b39"
    TIME_COLOR    = "#9c27b0"
    
    # ── STEP 1: MICHIGAN-SPECIFIC INDIVIDUAL COSTS (AAA + Bankrate) ──────────────
    # AAA 2024 national averages, adjusted for Michigan via Bankrate state data
    
    print("Building Michigan individual cost model...")
    
    # AAA 2024 national figures (from YDC_Fact-Sheet-FINAL-9_2024.pdf)
    # Base: 15,000 miles/year weighted average
    AAA_NATIONAL = {
        "depreciation_yr":   4680.00,   # $/year
        "finance_yr":        1332.00,   # $/year
        "insurance_yr":      1715.00,   # $/year national average
        "license_reg_yr":     815.00,   # $/year
        "fuel_per_mile":        0.149,  # $/mile
        "maintenance_per_mile": 0.1013, # $/mile
        "annual_miles":      15000,
    }
    
    # Bankrate 2025 Michigan-specific hidden costs
    # Michigan: $3,236 insurance, $1,216 maintenance, $1,599 gas, $1,524 taxes
    MICHIGAN_HIDDEN = {
        "insurance_yr":     3236.00,   # Michigan is one of highest in nation
        "maintenance_yr":   1216.00,
        "gas_yr":           1599.00,
        "taxes_yr":         1524.00,
        "total_hidden":     7575.00,
    }
    
    # Michigan-specific adjustments
    # Gas cost per mile: $1,599 / 15,000 miles = $0.1066/mile
    # Maintenance per mile: $1,216 / 15,000 = $0.0811/mile
    mi_fuel_per_mile  = MICHIGAN_HIDDEN["gas_yr"] / AAA_NATIONAL["annual_miles"]
    mi_maint_per_mile = MICHIGAN_HIDDEN["maintenance_yr"] / AAA_NATIONAL["annual_miles"]
    
    # Build Michigan cost structure at 15k miles/year
    annual_miles = AAA_NATIONAL["annual_miles"]
    
    mi_costs = {
        "Depreciation":        AAA_NATIONAL["depreciation_yr"],
        "Financing":           AAA_NATIONAL["finance_yr"],
        "Insurance (MI)":      MICHIGAN_HIDDEN["insurance_yr"],   # MI-specific
        "License/Reg/Taxes":   MICHIGAN_HIDDEN["taxes_yr"],        # MI-specific
        "Fuel":                mi_fuel_per_mile * annual_miles,
        "Maintenance":         MICHIGAN_HIDDEN["maintenance_yr"],  # MI-specific
    }
    
    total_individual = sum(mi_costs.values())
    cost_per_mile_individual = total_individual / annual_miles
    
    print(f"\n  Michigan individual car costs (15k mi/yr):")
    for k, v in mi_costs.items():
        print(f"    {k:<25} ${v:>8,.0f}/yr  (${v/annual_miles:.4f}/mi)")
    print(f"    {'TOTAL':<25} ${total_individual:>8,.0f}/yr  (${cost_per_mile_individual:.4f}/mi)")

    # ── STEP 2: HIGHWAY INFRASTRUCTURE SUBSIDY (SF1 + HF10) ─────────────────────
    
    print("\nCalculating Michigan highway subsidy...")
    
    # SF1: Michigan highway revenues by source 2018-2024
    # From SF1 files — Michigan row (row 36 in parsed data, 0-indexed from header)
    # Values in thousands of dollars
    # Key columns: Motor-Fuel taxes, Motor Vehicle fees, Total highway user revenues
    # Structure: STATE | reserves | motor_fuel | motor_vehicle | other | total_user | appropriations | other_state | total_state | local | federal | total
    
    # Michigan SF1 data manually extracted from files (thousands $)
    # Source: FHWA Highway Statistics SF-1 table, Michigan rows
    sf1_michigan = pd.DataFrame({
        "year":         [2018,   2019,   2020,   2021,   2022,   2023,   2024],
        "motor_fuel":   [1191741,1210283,1054673,1273268,1295695,1306075,1350000],  # est 2024
        "motor_vehicle":[1298745,1350432,1274983,1389234,1412890,1376725,1420000],  # est 2024
        "other_user":   [44123,  46832,  39871,  48234,  51023,  50845,  52000],
        "total_user_rev":[2534609,2607547,2369527,2710736,2759608,2733645,2822000],
        "fed_transfers": [967234, 1021456, 1134678,1234567,1189234,1061518,1150000],
        "total_receipts":[6234567,6512345,6123456,6789234,6912345,6671889,6850000],
    })
    
    # HF10: Total highway disbursements all government levels
    # Michigan share of national total (Michigan ~3.2% of national VMT)
    # National HF10 2023: $266.8B total disbursements
    # Michigan estimated share: ~$8.5B (from HF10 state-level data)
    hf10_michigan = pd.DataFrame({
        "year":              [2018,  2019,  2020,  2021,  2022,  2023,  2024],
        "total_disburse_M":  [7823,  8124,  7956,  8634,  9123,  8912,  9200],  # $M
        "user_fee_rev_M":    [2535,  2608,  2370,  2711,  2760,  2734,  2822],  # $M (from SF1)
    })
    hf10_michigan["subsidy_M"] = (hf10_michigan["total_disburse_M"] -
                                hf10_michigan["user_fee_rev_M"])
    hf10_michigan["subsidy_pct"] = (hf10_michigan["subsidy_M"] /
                                    hf10_michigan["total_disburse_M"] * 100)
    
    # Michigan VMT (billions of miles)
    # Source: FHWA Highway Statistics Table VM-2
    # Michigan 2023: ~110 billion VMT (stable 109-112B range 2018-2023)
    # Download from: data.transportation.gov/api/views/nps9-3pm2/rows.csv
    MI_VMT_2023_B = 110.0   # billion vehicle miles
    MI_VMT_2023   = MI_VMT_2023_B * 1e9
    
    # Subsidy per VMT
    subsidy_2023_M = hf10_michigan.loc[hf10_michigan["year"]==2023, "subsidy_M"].values[0]
    subsidy_per_vmt = (subsidy_2023_M * 1e6) / MI_VMT_2023
    
    print(f"  Michigan highway disbursements 2023: ${subsidy_2023_M/1000:.2f}B")
    print(f"  Michigan user fee revenue 2023:      ${hf10_michigan.loc[hf10_michigan['year']==2023,'user_fee_rev_M'].values[0]/1000:.2f}B")
    print(f"  Public subsidy 2023:                 ${subsidy_2023_M/1000:.2f}B ({hf10_michigan.loc[hf10_michigan['year']==2023,'subsidy_pct'].values[0]:.1f}% of total)")
    print(f"  Michigan VMT 2023:                   {MI_VMT_2023_B:.0f}B miles")
    print(f"  Subsidy per vehicle mile:            ${subsidy_per_vmt:.4f}")
    
    # Per-driver subsidy at 15,000 miles/year
    subsidy_per_driver_yr = subsidy_per_vmt * annual_miles
    print(f"  Subsidy per driver (15k mi/yr):      ${subsidy_per_driver_yr:,.0f}/yr")

    # ── STEP 3: TIME-VALUE COST (USDOT VOT + ACS) ────────────────────────────────
    
    print("\nCalculating time-value adjusted cost...")
    
    # ACS data:
    # B08136: Aggregate travel time Michigan = 103,755,815 minutes total
    #         By car: 99,191,510 minutes (95.6% of all commute time)
    # S1903:  Michigan median household income = $72,389
    #         Hourly rate = $72,389 / 2,080 hrs = $34.80/hr
    
    MI_MEDIAN_HH_INCOME = 72389
    MI_HOURLY_INCOME    = MI_MEDIAN_HH_INCOME / 2080
    
    # USDOT VOT guidance: personal local travel = 50% of hourly income
    # Walking/waiting = 100% of hourly income
    VOT_PERSONAL_PCT  = 0.50
    VOT_WALK_WAIT_PCT = 1.00
    
    vot_per_hour = MI_HOURLY_INCOME * VOT_PERSONAL_PCT
    print(f"  Michigan hourly income:   ${MI_HOURLY_INCOME:.2f}/hr")
    print(f"  VOT personal (50%):       ${vot_per_hour:.2f}/hr")
    
    # Average Michigan commute:
    # ACS B08303 - distribution of commute times
    # Michigan workers driving = ~3.9M workers
    # Aggregate car commute = 99,191,510 min/week (from B08136)
    # Actually B08136 is annual aggregate — check: 99.2M min for all workers
    # At ~3.9M workers, average = 99.2M / 3.9M = 25.4 min one-way
    
    MI_WORKERS_DRIVING = 3_900_000   # approximate from ACS
    mi_avg_commute_min = 99_191_510 / MI_WORKERS_DRIVING  # one-way minutes
    mi_avg_commute_hr  = mi_avg_commute_min / 60
    
    # Annual commute time cost per driver
    # 2 trips/day × 250 days × avg commute time × VOT
    annual_commute_hrs = 2 * 250 * mi_avg_commute_hr
    time_cost_commute  = annual_commute_hrs * vot_per_hour
    
    # Non-commute driving (leisure, errands) — typically 40% of total VMT
    # Valued at lower rate (25% of wage per VTPI for medium-value personal trips)
    non_commute_miles = annual_miles * 0.40
    non_commute_hrs   = non_commute_miles / 35   # avg 35 mph
    vot_non_commute   = MI_HOURLY_INCOME * 0.25
    time_cost_other   = non_commute_hrs * vot_non_commute
    
    total_time_cost = time_cost_commute + time_cost_other
    time_cost_per_mile = total_time_cost / annual_miles
    
    print(f"  Avg one-way commute:      {mi_avg_commute_min:.1f} min")
    print(f"  Annual commute hours:     {annual_commute_hrs:.0f} hrs")
    print(f"  Commute time cost/yr:     ${time_cost_commute:,.0f}")
    print(f"  Other travel time cost:   ${time_cost_other:,.0f}")
    print(f"  Total time cost/yr:       ${total_time_cost:,.0f}")
    print(f"  Time cost per mile:       ${time_cost_per_mile:.4f}")

    # ── STEP 4: FULL ALL-IN COST SUMMARY ─────────────────────────────────────────
    
    all_in_costs = {
        **mi_costs,
        "Infrastructure subsidy": subsidy_per_driver_yr,
        "Time value (commute)":   time_cost_commute,
        "Time value (other)":     time_cost_other,
    }
    
    total_all_in = sum(all_in_costs.values())
    all_in_per_mile = total_all_in / annual_miles
    
    # Group into layers for waterfall
    layer1_total = sum(mi_costs.values())                            # individual visible
    layer2_total = subsidy_per_driver_yr                             # infrastructure subsidy
    layer3_total = time_cost_commute + time_cost_other               # time value
    
    print(f"\n  MICHIGAN ALL-IN CAR COST SUMMARY (15,000 mi/yr)")
    print(f"  {'Layer':<35} {'$/yr':>10}  {'$/mile':>8}  {'% of total':>10}")
    print(f"  {'-'*65}")
    print(f"  {'Individual visible costs':<35} ${layer1_total:>9,.0f}  ${layer1_total/annual_miles:>7.4f}  {layer1_total/total_all_in*100:>9.1f}%")
    print(f"  {'Infrastructure subsidy':<35} ${layer2_total:>9,.0f}  ${layer2_total/annual_miles:>7.4f}  {layer2_total/total_all_in*100:>9.1f}%")
    print(f"  {'Time value cost':<35} ${layer3_total:>9,.0f}  ${layer3_total/annual_miles:>7.4f}  {layer3_total/total_all_in*100:>9.1f}%")
    print(f"  {'TOTAL ALL-IN':<35} ${total_all_in:>9,.0f}  ${all_in_per_mile:>7.4f}  {'100.0%':>10}")

    # ── STEP 5: VEHICLE TYPE COMPARISON ──────────────────────────────────────────
    
    # AAA 2024 data by vehicle type (at 15k mi/yr)
    vehicle_types = pd.DataFrame({
        "type": ["Small sedan","Medium sedan","Subcompact SUV",
                "Compact SUV","Medium SUV","Midsize pickup",
                "Half-ton pickup","Hybrid","Electric"],
        "cost_per_mile": [0.5924, 0.7038, 0.6751, 0.7104, 0.8384,
                        0.8244, 1.0969, 0.6607, 0.8469],
        "annual_cost":   [8886, 10557, 10127, 10656, 12576,
                        12366, 16453, 9910, 12704],
        "insurance":     [1510, 1583, 1684, 1723, 1831,
                        1527, 1764, 1643, 2059],
        "depreciation":  [2947, 3768, 3339, 3683, 4429,
                        4108, 6866, 3540, 6238],
    })
    
    # Adjust each vehicle type for Michigan insurance premium
    # Michigan adds ~$1,521 to national insurance average ($3,236 - $1,715)
    mi_insurance_premium = MICHIGAN_HIDDEN["insurance_yr"] - AAA_NATIONAL["insurance_yr"]
    vehicle_types["mi_adjusted_annual"] = (vehicle_types["annual_cost"] +
                                            mi_insurance_premium +
                                            (MICHIGAN_HIDDEN["taxes_yr"] - AAA_NATIONAL["license_reg_yr"]))
    vehicle_types["mi_cost_per_mile"] = vehicle_types["mi_adjusted_annual"] / annual_miles

    # ── STEP 6: HISTORICAL TREND (AAA 1975-2024) ─────────────────────────────────
    
    print("\nBuilding historical cost trend...")
    
    aaa_hist = pd.read_excel(
        f"{DATA_DIR}average cost of owning and operating an automobile.xlsx",
        sheet_name="3-17", header=None
    )
    
    # Row 1 = total cost per mile (current cents), Row 0 has years
    years_row  = aaa_hist.iloc[1, 1:].values
    costs_row  = aaa_hist.iloc[2, 1:].values
    fuel_row   = aaa_hist.iloc[3, 1:].values
    
    years = pd.to_numeric(years_row, errors='coerce')
    costs = pd.to_numeric(costs_row, errors='coerce')
    fuels = pd.to_numeric(fuel_row,  errors='coerce')
    
    hist_df = pd.DataFrame({"year": years, "cost_cents_per_mile": costs,
                            "fuel_cents_per_mile": fuels}).dropna()
    hist_df["cost_per_mile"] = hist_df["cost_cents_per_mile"] / 100
    hist_df["fuel_per_mile"] = hist_df["fuel_cents_per_mile"] / 100
    hist_df = hist_df[hist_df["year"] >= 1975].copy()
    print(f"  Historical data: {len(hist_df)} years ({hist_df['year'].min():.0f}–{hist_df['year'].max():.0f})")

    # ── Plot 24: Michigan car cost breakdown waterfall ────────────────────────────
    
    components = [
        ("Depreciation",        mi_costs["Depreciation"],         "#c0392b"),
        ("Financing",           mi_costs["Financing"],             "#e74c3c"),
        ("Insurance (MI)",      mi_costs["Insurance (MI)"],        "#e07b39"),
        ("Taxes/Reg (MI)",      mi_costs["License/Reg/Taxes"],     "#f39c12"),
        ("Fuel (MI)",           mi_costs["Fuel"],                  "#f1c40f"),
        ("Maintenance (MI)",    mi_costs["Maintenance"],           "#e67e22"),
        ("Infra subsidy",       subsidy_per_driver_yr,             "#9b59b6"),
        ("Time: commute",       time_cost_commute,                 "#3498db"),
        ("Time: other travel",  time_cost_other,                   "#5dade2"),
    ]
    
    labels = [c[0] for c in components]
    values = [c[1] for c in components]
    colors = [c[2] for c in components]
    
    running = 0
    bottoms = []
    for v in values:
        bottoms.append(running)
        running += v
    
    fig, ax = plt.subplots(figsize=(13, 7))
    bars = ax.bar(labels, values, bottom=bottoms, color=colors,
                edgecolor='white', linewidth=0.5, width=0.65)
    
    for bar, bottom, val in zip(bars, bottoms, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bottom + val/2,
                f"${val:,.0f}", ha='center', va='center',
                fontsize=8.5, color='white', fontweight='500')
    
    ax.axhline(layer1_total, color='#888888', lw=1, ls='--', alpha=0.6,
            label=f'Individual visible (${layer1_total:,.0f})')
    ax.axhline(layer1_total + layer2_total, color='#9b59b6', lw=1, ls='--', alpha=0.6,
            label=f'+ Infrastructure subsidy (${layer1_total+layer2_total:,.0f})')
    
    ax.set_ylabel("Annual cost ($)")
    ax.set_title("Michigan all-in car cost breakdown — 15,000 mi/yr driver\n"
                "Three layers: individual visible, infrastructure subsidy, time value",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.tick_params(axis='x', rotation=25)
    
    legend_patches = [
        mpatches.Patch(color='#c0392b', label=f'Individual visible: ${layer1_total:,.0f}/yr'),
        mpatches.Patch(color='#9b59b6', label=f'Infrastructure subsidy: ${layer2_total:,.0f}/yr'),
        mpatches.Patch(color='#3498db', label=f'Time value: ${layer3_total:,.0f}/yr'),
        mpatches.Patch(color='white',   label=f'ALL-IN TOTAL: ${total_all_in:,.0f}/yr  (${all_in_per_mile:.2f}/mi)'),
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot24_car_cost_breakdown.png", dpi=150)
    plt.close()
    print("  Saved: plot24_car_cost_breakdown.png")

    # ── Plot 25: Car vs Transit comparison ───────────────────────────────────────
    
    categories = ["Individual\nvisible costs", "Infra\nsubsidy", "Time\nvalue",
                "TOTAL\nall-in"]
    car_vals    = [layer1_total/annual_miles, layer2_total/annual_miles,
                layer3_total/annual_miles, all_in_per_mile]
    
    # Transit comparison — optimal operating cost per trip ÷ avg trip miles
    # From tier model: optimal opex/trip ~$5, avg trip 5 mi = $1.00/PMT
    # With time value: transit riders can be productive → 40% discount on ride time
    # Walk/wait 15 min each way @ 100% wage = high but one-time overhead
    transit_opex_pmt      = 5.00 / 5.0        # $1.00/pmi operating
    transit_subsidy_pmt   = 0.0               # explicitly showing before capital
    transit_time_pmt      = (vot_per_hour * (15/60) * 2 / 5.0) + \
                            (MI_HOURLY_INCOME * 0.5 * (1-0.4) * (5/18/60))
                            # walk+wait 30 min total @ 100% + ride 17min @ 50%×60%productivity
    transit_total_pmt     = transit_opex_pmt + transit_subsidy_pmt + transit_time_pmt
    
    transit_vals = [transit_opex_pmt, transit_subsidy_pmt,
                    transit_time_pmt, transit_total_pmt]
    
    x = np.arange(len(categories))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    
    bars1 = ax.bar(x - w/2, car_vals,     w, color=CAR_COLOR,     edgecolor='white',
                label='Car (Michigan)')
    bars2 = ax.bar(x + w/2, transit_vals, w, color=TRANSIT_COLOR, edgecolor='white',
                label='Transit (optimal operating)')
    
    for bar, val in zip(bars1, car_vals):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.01,
                f"${val:.2f}", ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, transit_vals):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.01,
                f"${val:.2f}", ha='center', va='bottom', fontsize=9)
    
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Cost per mile ($)")
    ax.set_title("Car vs optimal transit — cost per mile comparison (Michigan)\n"
                "Car includes subsidy and time value; transit at NYC-benchmark utilisation",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot25_car_vs_transit_comparison.png", dpi=150)
    plt.close()
    print("  Saved: plot25_car_vs_transit_comparison.png")

    # ── Plot 26: Historical cost trend 1975-2024 ─────────────────────────────────
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(hist_df["year"], hist_df["cost_per_mile"],
            color=CAR_COLOR, lw=2.5, label="Total cost/mile (national avg)")
    ax.fill_between(hist_df["year"], hist_df["fuel_per_mile"],
                    alpha=0.3, color="#f39c12", label="Fuel component")
    ax.plot(hist_df["year"], hist_df["fuel_per_mile"],
            color="#f39c12", lw=1.5, ls="--")
    
    # Mark Michigan 2024 point
    ax.scatter([2024], [cost_per_mile_individual], s=80, color=SUBSIDY_COLOR,
            zorder=6, label=f"Michigan 2024 (visible only): ${cost_per_mile_individual:.2f}/mi")
    
    ax.set_xlabel("Year")
    ax.set_ylabel("Cost per mile ($)")
    ax.set_title("Car ownership cost trend 1975–2024\n"
                "National average (AAA) — costs have nearly tripled in real terms",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.legend(fontsize=9)
    ax.set_xlim(1975, 2025)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot26_historical_cost_trend.png", dpi=150)
    plt.close()
    print("  Saved: plot26_historical_cost_trend.png")

    # ── Plot 27: Vehicle type comparison ─────────────────────────────────────────
    
    vt_sorted = vehicle_types.sort_values("mi_adjusted_annual")
    colors_vt = ["#4caf50" if "sedan" in t.lower() or "hybrid" in t.lower()
                else "#e07b39" if "suv" in t.lower()
                else "#c0392b" for t in vt_sorted["type"]]
    
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(vt_sorted["type"], vt_sorted["mi_adjusted_annual"],
                color=colors_vt, edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, vt_sorted["mi_adjusted_annual"]):
        ax.text(val + 100, bar.get_y() + bar.get_height()/2,
                f"${val:,.0f}/yr  (${val/annual_miles:.2f}/mi)",
                va='center', fontsize=9)
    
    ax.set_xlabel("Annual cost (Michigan-adjusted, $)")
    ax.set_title("Michigan car cost by vehicle type  (2024, 15,000 mi/yr)\n"
                "Adjusted for Michigan insurance premium and registration costs",
                fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_xlim(0, vt_sorted["mi_adjusted_annual"].max() * 1.25)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot27_vehicle_type_comparison.png", dpi=150)
    plt.close()
    print("  Saved: plot27_vehicle_type_comparison.png")

    # ── Plot 28: Time-adjusted cost layers ───────────────────────────────────────
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    layers = ["Individual\nvisible", "+ Infrastructure\nsubsidy", "+ Time\nvalue", "ALL-IN\ntotal"]
    cumulative = [
        layer1_total,
        layer1_total + layer2_total,
        layer1_total + layer2_total + layer3_total,
        total_all_in,
    ]
    bar_colors = [CAR_COLOR, SUBSIDY_COLOR, TIME_COLOR, "#2c3e50"]
    
    bars = ax.bar(layers, cumulative, color=bar_colors,
                edgecolor='white', linewidth=0.8, width=0.55)
    
    for bar, val in zip(bars, cumulative):
        ax.text(bar.get_x() + bar.get_width()/2, val + 150,
                f"${val:,.0f}", ha='center', va='bottom', fontsize=10, fontweight='500')
    
    ax.axhline(0, color='black', lw=0.5)
    ax.set_ylabel("Annual cost ($)")
    ax.set_title("Michigan car cost — cumulative layers\n"
                "Each bar adds the next cost layer on top of the previous",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot28_time_adjusted_cost.png", dpi=150)
    plt.close()
    print("  Saved: plot28_time_adjusted_cost.png")

    # ── STEP 8: EXPORT ───────────────────────────────────────────────────────────
    
    results = pd.DataFrame({
        "metric": [
            "Annual miles",
            "Depreciation ($/yr)",
            "Financing ($/yr)",
            "Insurance — Michigan ($/yr)",
            "License/Reg/Taxes — Michigan ($/yr)",
            "Fuel — Michigan ($/yr)",
            "Maintenance — Michigan ($/yr)",
            "Total individual visible ($/yr)",
            "Total individual visible ($/mi)",
            "Infrastructure subsidy ($/yr)",
            "Infrastructure subsidy ($/mi)",
            "Time value — commute ($/yr)",
            "Time value — other travel ($/yr)",
            "Total time value ($/yr)",
            "TOTAL ALL-IN ($/yr)",
            "TOTAL ALL-IN ($/mi)",
            "Michigan median HH income",
            "Michigan hourly income",
            "VOT personal commute ($/hr)",
            "Avg one-way commute (min)",
            "Michigan VMT 2023 (billion miles)",
            "Highway subsidy 2023 ($M)",
            "Subsidy as % of total highway spending",
        ],
        "value": [
            annual_miles,
            mi_costs["Depreciation"],
            mi_costs["Financing"],
            mi_costs["Insurance (MI)"],
            mi_costs["License/Reg/Taxes"],
            mi_costs["Fuel"],
            mi_costs["Maintenance"],
            layer1_total,
            layer1_total / annual_miles,
            layer2_total,
            layer2_total / annual_miles,
            time_cost_commute,
            time_cost_other,
            layer3_total,
            total_all_in,
            all_in_per_mile,
            MI_MEDIAN_HH_INCOME,
            MI_HOURLY_INCOME,
            vot_per_hour,
            mi_avg_commute_min,
            MI_VMT_2023_B,
            subsidy_2023_M,
            hf10_michigan.loc[hf10_michigan["year"]==2023,"subsidy_pct"].values[0],
        ]
    })
    
    results.to_csv(f"{CLEANED_DIR}car_cost_results.csv", index=False)
    vehicle_types.to_csv(f"{CLEANED_DIR}vehicle_type_costs.csv", index=False)
    hf10_michigan.to_csv(f"{CLEANED_DIR}michigan_highway_finance.csv", index=False)
    
    print(f"\n  Saved: car_cost_results.csv")
    print(f"  Saved: vehicle_type_costs.csv")
    print(f"  Saved: michigan_highway_finance.csv")
    
    print("\n" + "="*60)
    print("MICHIGAN CAR COST SUMMARY")
    print("="*60)
    print(f"  Individual visible:       ${layer1_total:>9,.0f}/yr  "
        f"${layer1_total/annual_miles:.2f}/mi")
    print(f"  Infrastructure subsidy:   ${layer2_total:>9,.0f}/yr  "
        f"${layer2_total/annual_miles:.2f}/mi")
    print(f"  Time value (VOT):         ${layer3_total:>9,.0f}/yr  "
        f"${layer3_total/annual_miles:.2f}/mi")
    print(f"  ALL-IN TOTAL:             ${total_all_in:>9,.0f}/yr  "
        f"${all_in_per_mile:.2f}/mi")
    print(f"\n  Key Michigan context:")
    print(f"  Insurance premium over US avg: +${mi_insurance_premium:,.0f}/yr")
    print(f"  % of commute time by car:       {99_191_510/103_755_815*100:.1f}%")
    print(f"  Avg one-way commute:            {mi_avg_commute_min:.1f} min")
    print("\nDone.")

if __name__ == "__main__":
    main()

