
"""
ntd_benchmark.py
=================
Step 2 in the Michigan transit analysis pipeline.
Reads from ntd_system_clean.csv produced by ntd_analysis.py.
 
What this file does:
  1. Fixes known state-code join artifact from agency info
  2. Attaches population density from agency file
  3. Builds density vs performance scatter (the core benchmark visual)
  4. Computes a Michigan potential score — where on the performance
     curve Michigan agencies could land given realistic density assumptions
  5. Exports benchmark_clean.csv for use in ntd_synthetic_control.py
 
Outputs:
  benchmark_clean.csv
  plot5_density_vs_cost.png
  plot6_density_vs_farebox.png
  plot7_nyc_gap_waterfall.png
  plot8_performance_curve_projection.png
"""
 
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

from scipy.stats import linregress  

import warnings
import os
warnings.filterwarnings("ignore")

def main():

    # ── CONFIG ────────────────────────────────────────────────────────────────────

    BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR    = os.path.join(BASE_DIR, "..", "data") + os.sep
    PLOTS_DIR   = os.path.join(BASE_DIR, "..", "plots") + os.sep
    CLEANED_DIR = os.path.join(BASE_DIR, "..", "cleaned data") + os.sep
    AGENCY_FILE = "2024 Agency Information_250922.xlsx"
    
    # Correct state codes (NTD join artifact — some peers pulled wrong state row)
    STATE_CORRECTIONS = {
        30019: "IL",   # Chicago CTA
        40022: "OH",   # Cleveland RTA
        21028: "PA",   # Pittsburgh PAT
        50008: "MN",   # Minneapolis
        30004: "CO",   # Denver RTD
        40056: "UT",   # Salt Lake City UTA
        30006: "OR",   # Portland TriMet
        20008: "NY",   # NYC MTA
    }
    
    TARGET_IDS = {50119: "DDOT", 50031: "SMART", 50141: "QLine"}
    PEER_IDS = {
        20008: "NYC MTA",
        30019: "Chicago CTA",
        40022: "Cleveland RTA",
        50008: "Minneapolis Metro Transit",
        30004: "Denver RTD",
        40056: "Salt Lake City UTA",
        30006: "Portland TriMet",
        50033: "Grand Rapids Rapid",
        50036: "Lansing CATA",
        50040: "Ann Arbor TheRide",
    }
    ALL_IDS = {**TARGET_IDS, **PEER_IDS}
    
    # Visual groupings
    GROUP_COLORS = {
        "Michigan targets":  "#1a6faf",
        "Michigan peers":    "#5ba3d9",
        "Density benchmark": "#e07b39",
        "NYC baseline":      "#c0392b",
    }
    
    AGENCY_GROUPS = {
        50119: "Michigan targets",
        50031: "Michigan targets",
        50141: "Michigan targets",
        50033: "Michigan peers",
        50036: "Michigan peers",
        50040: "Michigan peers",
        20008: "NYC baseline",
        30019: "Density benchmark",
        40022: "Density benchmark",
        50008: "Density benchmark",
        30004: "Density benchmark",
        40056: "Density benchmark",
        30006: "Density benchmark",
    }
    
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#f8f8f8",
        "axes.grid":        True,
        "grid.color":       "white",
        "grid.linewidth":   1.2,
        "font.size":        11,
    })
    
    # ── STEP 1: LOAD & FIX DATA ───────────────────────────────────────────────────
    
    print("Loading ntd_system_clean.csv...")
    df = pd.read_csv(f"{CLEANED_DIR}ntd_system_clean.csv")
    print(f"  Rows: {len(df)}  |  Agencies: {df['ntd_id'].nunique()}")
    
    # Fix state code artifacts
    df["state"] = df["ntd_id"].map(STATE_CORRECTIONS).fillna(df["state"])

    # ── STEP 2: ATTACH DENSITY FROM AGENCY FILE ──────────────────────────────────
    
    print("Attaching density from agency file...")
    agency = pd.read_excel(f"{DATA_DIR}{AGENCY_FILE}")
    agency.columns = agency.columns.str.strip()
    
    # Density is UZA-level — use UZA Population / UZA Area SQ Miles
    # Pull one row per NTD ID (avoid duplicates from multi-mode reporting)
    agency_density = agency[agency["NTD ID"].isin(ALL_IDS.keys())].copy()
    agency_density = agency_density.drop_duplicates(subset="NTD ID")
    
    agency_density["uza_density"] = (
        agency_density["Population"] / agency_density["Sq Miles"]
    ).replace([np.inf, -np.inf], np.nan)
    
    agency_density["service_area_density"] = (
        agency_density["Service Area Pop"] / agency_density["Service Area Sq Miles"]
    ).replace([np.inf, -np.inf], np.nan)
    
    density_map = agency_density.set_index("NTD ID")[
        ["uza_density", "service_area_density", "Service Area Pop"]
    ].to_dict("index")
    
    df["uza_density"]          = df["ntd_id"].map(lambda x: density_map.get(x, {}).get("uza_density"))
    df["service_area_density"] = df["ntd_id"].map(lambda x: density_map.get(x, {}).get("service_area_density"))
    df["service_area_pop"]     = df["ntd_id"].map(lambda x: density_map.get(x, {}).get("Service Area Pop"))
    df["group"]                = df["ntd_id"].map(AGENCY_GROUPS).fillna("Other")
    
    print("  Density attached for agencies:")
    chk = df[df["year"] == 2024][["label","uza_density","service_area_density"]].drop_duplicates()
    print(chk.sort_values("uza_density", ascending=False).to_string(index=False))

    # ── STEP 3: FILTER TO 2024 BENCHMARK SNAPSHOT ────────────────────────────────
    
    bench = df[df["year"] == 2024].copy()
    bench = bench.dropna(subset=["cost_per_trip", "uza_density"])
    
    # Drop QLine from density model — streetcar is not a network-level system
    # keep it in financial comparisons but exclude from regression
    bench_model = bench[bench["ntd_id"] != 50141].copy()
    
    print(f"\nBenchmark snapshot (2024): {len(bench_model)} agencies for regression")

    
    # ── STEP 4: DENSITY vs COST_PER_TRIP SCATTER + REGRESSION ───────────────────
    
    print("\nBuilding density vs performance model...")
    
    # Log-transform density (relationship is log-linear, not linear)
    bench_model["log_density"] = np.log10(bench_model["uza_density"].clip(lower=1))
    bench_model["log_cpt"]     = np.log10(bench_model["cost_per_trip"].clip(lower=0.01))
    
    # Fit regression on log-log space
    valid = bench_model.dropna(subset=["log_density", "log_cpt"])
    slope, intercept, r, p, se = linregress(valid["log_density"], valid["log_cpt"])
    
    print(f"  Log-log regression: slope={slope:.3f}, intercept={intercept:.3f}, "
        f"R²={r**2:.3f}, p={p:.4f}")
    
    # Generate regression line
    x_range = np.linspace(valid["log_density"].min() - 0.1,
                        valid["log_density"].max() + 0.1, 200)
    y_range = slope * x_range + intercept

    # ── Plot 5: Density vs Cost Per Trip ─────────────────────────────────────────
    
    fig, ax = plt.subplots(figsize=(11, 7))
    
    # Plot regression band
    y_upper = y_range + 1.96 * se * np.sqrt(len(valid))
    y_lower = y_range - 1.96 * se * np.sqrt(len(valid))
    ax.fill_between(10**x_range, 10**y_lower, 10**y_upper,
                    alpha=0.1, color="#888888", label="95% confidence band")
    ax.plot(10**x_range, 10**y_range,
            color="#888888", lw=1.5, ls="--", label="Regression trend")
    
    # Plot each agency
    for _, row in bench_model.iterrows():
        color = GROUP_COLORS.get(row["group"], "#999999")
        size  = 120 if row["group"] in ("Michigan targets", "NYC baseline") else 70
        ax.scatter(row["uza_density"], row["cost_per_trip"],
                color=color, s=size, zorder=5, edgecolors="white", lw=0.8)
        # Label offset to avoid overlap
        x_offset = row["uza_density"] * 1.04
        ax.annotate(row["label"],
                    xy=(row["uza_density"], row["cost_per_trip"]),
                    xytext=(x_offset, row["cost_per_trip"]),
                    fontsize=8.5, va="center",
                    color=GROUP_COLORS.get(row["group"], "#555555"))
    
    # Reference line: NYC
    nyc = bench_model[bench_model["ntd_id"] == 20008]
    if len(nyc):
        ax.axhline(nyc["cost_per_trip"].values[0], color="#c0392b",
                lw=1, ls=":", alpha=0.6, label=f"NYC baseline (${nyc['cost_per_trip'].values[0]:.2f}/trip)")
    
    # Legend patches
    legend_patches = [
        mpatches.Patch(color=v, label=k) for k, v in GROUP_COLORS.items()
    ]
    legend_patches.append(mpatches.Patch(color="#888888", alpha=0.3, label="95% confidence band"))
    ax.legend(handles=legend_patches, fontsize=9, loc="upper right")
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("UZA population density (people/sq mi, log scale)", fontsize=11)
    ax.set_ylabel("Operating cost per trip ($ log scale)", fontsize=11)
    ax.set_title("Transit performance vs urban density  (2024)\n"
                "Higher density → lower cost per trip", fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot5_density_vs_cost.png", dpi=150)
    plt.close()
    print("  Saved: plot5_density_vs_cost.png")
    
    # ── Plot 6: Density vs Farebox Recovery ──────────────────────────────────────
    
    bench_fb = bench_model.dropna(subset=["farebox_recovery", "uza_density"])
    slope_fb, intercept_fb, r_fb, p_fb, se_fb = linregress(
        np.log10(bench_fb["uza_density"].clip(lower=1)),
        bench_fb["farebox_recovery"]
    )
    
    x_r = np.linspace(np.log10(bench_fb["uza_density"].min()) - 0.1,
                    np.log10(bench_fb["uza_density"].max()) + 0.1, 200)
    y_r = slope_fb * x_r + intercept_fb
    
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(10**x_r, y_r * 100, color="#888888", lw=1.5, ls="--",
            label=f"Trend  (R²={r_fb**2:.2f})")
    
    for _, row in bench_fb.iterrows():
        color = GROUP_COLORS.get(row["group"], "#999999")
        size  = 120 if row["group"] in ("Michigan targets", "NYC baseline") else 70
        ax.scatter(row["uza_density"], row["farebox_recovery"] * 100,
                color=color, s=size, zorder=5, edgecolors="white", lw=0.8)
        ax.annotate(row["label"],
                    xy=(row["uza_density"], row["farebox_recovery"] * 100),
                    xytext=(row["uza_density"] * 1.04, row["farebox_recovery"] * 100),
                    fontsize=8.5, va="center",
                    color=GROUP_COLORS.get(row["group"], "#555555"))
    
    ax.axhline(100, color="#cc3333", lw=1, ls=":", label="Break-even (100%)")
    
    legend_patches = [mpatches.Patch(color=v, label=k) for k, v in GROUP_COLORS.items()]
    ax.legend(handles=legend_patches, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("UZA population density (people/sq mi, log scale)", fontsize=11)
    ax.set_ylabel("Farebox recovery (%)", fontsize=11)
    ax.set_title("Farebox recovery vs urban density  (2024)\n"
                "Denser cities recover more of their costs from fares", fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot6_density_vs_farebox.png", dpi=150)
    plt.close()
    print("  Saved: plot6_density_vs_farebox.png")

    # ── STEP 5: NYC GAP WATERFALL ─────────────────────────────────────────────────
    # Shows the components of the gap between DDOT and NYC on cost per trip
    
    print("\nBuilding NYC gap waterfall...")
    
    nyc_row  = bench[bench["ntd_id"] == 20008].iloc[0]
    ddot_row = bench[bench["ntd_id"] == 50119].iloc[0]
    
    # Decompose gap into:
    #   ridership scale  (UPT difference normalised to VRM)
    #   network density  (pax per VRM)
    #   fare recovery    (fare revenue per trip)
    #   residual         (everything else — wage rates, overhead, etc.)
    
    nyc_cpt  = nyc_row["cost_per_trip"]
    ddot_cpt = ddot_row["cost_per_trip"]
    total_gap = ddot_cpt - nyc_cpt
    
    # Component estimates
    ridership_effect = (
        (nyc_row["pax_per_vrm"] - ddot_row["pax_per_vrm"]) *
        ddot_row["cost_per_vrm"] / ddot_row["pax_per_vrm"]
    )
    fare_effect = nyc_row["fare_revenue"] / nyc_row["upt"] - ddot_row["fare_revenue"] / ddot_row["upt"]
    residual    = total_gap - ridership_effect - fare_effect
    
    components = {
        "NYC baseline\ncost/trip":         nyc_cpt,
        "+ Ridership\ndensity gap":        ridership_effect,
        "+ Fare collection\ngap":          fare_effect,
        "+ Operating\nresidual":           residual,
        "= DDOT actual\ncost/trip":        ddot_cpt,
    }
    
    labels = list(components.keys())
    values = list(components.values())
    
    running = nyc_cpt
    bottoms, heights, colors_wf = [], [], []
    for i, (lbl, val) in enumerate(components.items()):
        if i == 0:
            bottoms.append(0)
            heights.append(val)
            colors_wf.append("#c0392b")
        elif i == len(components) - 1:
            bottoms.append(0)
            heights.append(val)
            colors_wf.append("#1a6faf")
        else:
            bottoms.append(running)
            heights.append(val)
            colors_wf.append("#e07b39" if val > 0 else "#4caf50")
            running += val
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, heights, bottom=bottoms,
                color=colors_wf, edgecolor="white", linewidth=0.8, width=0.6)
    
    for bar, bottom, val in zip(bars, bottoms, heights):
        y_pos = bottom + val / 2
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"${val:+.2f}" if val != nyc_cpt and val != ddot_cpt else f"${val:.2f}",
                ha="center", va="center", fontsize=10, fontweight="500", color="white")
    
    ax.set_ylabel("Cost per trip ($)")
    ax.set_title("Gap decomposition: DDOT vs NYC MTA  (2024)\n"
                "What drives the $5.45/trip difference", fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    max_top = max(b + h for b, h in zip(bottoms, heights))
    ax.set_ylim(0, max_top * 1.12)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot7_nyc_gap_waterfall.png", dpi=150)
    plt.close()
    print("  Saved: plot7_nyc_gap_waterfall.png")
    
    # ── STEP 6: PERFORMANCE CURVE PROJECTION ─────────────────────────────────────
    # Given the density-performance regression, project what DDOT/SMART
    # metrics would look like at density levels comparable to peer cities
    
    print("\nBuilding performance curve projection...")
    
    # Density scenarios for Michigan — what if transit investment induced
    # transit-oriented development and effective density increased?
    mi_current_density = ddot_row["uza_density"]
    
    density_scenarios = {
        "Current\n(Detroit UZA)":          mi_current_density,
        "Ann Arbor\nlevel":                 bench[bench["ntd_id"] == 50040]["uza_density"].values[0],
        "Minneapolis\nlevel":               bench[bench["ntd_id"] == 50008]["uza_density"].values[0],
        "Portland\nlevel":                  bench[bench["ntd_id"] == 30006]["uza_density"].values[0],
        "Chicago\nlevel":                   bench[bench["ntd_id"] == 30019]["uza_density"].values[0],
        "NYC\nlevel":                       nyc_row["uza_density"],
    }
    
    # Project cost per trip from log-log regression
    projected_cpt = {
        label: 10 ** (slope * np.log10(max(d, 1)) + intercept)
        for label, d in density_scenarios.items()
    }
    
    # Project farebox recovery from log-linear regression
    projected_fb = {
        label: max(0, slope_fb * np.log10(max(d, 1)) + intercept_fb)
        for label, d in density_scenarios.items()
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    
    scenario_labels = list(density_scenarios.keys())
    cpt_vals = [projected_cpt[l] for l in scenario_labels]
    fb_vals  = [projected_fb[l] * 100 for l in scenario_labels]
    
    bar_colors = ["#1a6faf"] + ["#5ba3d9"] * 3 + ["#e07b39", "#c0392b"]
    
    # Cost per trip projection
    bars1 = ax1.bar(scenario_labels, cpt_vals, color=bar_colors,
                    edgecolor="white", linewidth=0.8)
    ax1.axhline(nyc_row["cost_per_trip"], color="#c0392b", lw=1.5,
                ls="--", label=f"NYC actual (${nyc_row['cost_per_trip']:.2f})")
    ax1.axhline(ddot_row["cost_per_trip"], color="#1a6faf", lw=1.5,
                ls=":", label=f"DDOT actual (${ddot_row['cost_per_trip']:.2f})")
    for bar, val in zip(bars1, cpt_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.1,
                f"${val:.2f}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylabel("Projected cost per trip ($)")
    ax1.set_title("Projected cost per trip\nby density scenario", fontsize=12)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax1.legend(fontsize=8)
    ax1.tick_params(axis="x", labelsize=8)
    
    # Farebox recovery projection
    bars2 = ax2.bar(scenario_labels, fb_vals, color=bar_colors,
                    edgecolor="white", linewidth=0.8)
    ax2.axhline(nyc_row["farebox_recovery"] * 100, color="#c0392b", lw=1.5,
                ls="--", label=f"NYC actual ({nyc_row['farebox_recovery']*100:.1f}%)")
    ax2.axhline(ddot_row["farebox_recovery"] * 100, color="#1a6faf", lw=1.5,
                ls=":", label=f"DDOT actual ({ddot_row['farebox_recovery']*100:.1f}%)")
    for bar, val in zip(bars2, fb_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.3,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Projected farebox recovery (%)")
    ax2.set_title("Projected farebox recovery\nby density scenario", fontsize=12)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
    ax2.legend(fontsize=8)
    ax2.tick_params(axis="x", labelsize=8)
    
    fig.suptitle("Michigan transit potential under density scenarios\n"
                "(projected from density-performance regression, 2024 data)",
                fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot8_performance_curve_projection.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: plot8_performance_curve_projection.png")
    
    # ── STEP 7: PRINT PROJECTION TABLE ───────────────────────────────────────────
    
    print("\n" + "=" * 65)
    print("MICHIGAN POTENTIAL — PROJECTED METRICS BY DENSITY SCENARIO")
    print("=" * 65)
    proj_table = pd.DataFrame({
        "Scenario":               scenario_labels,
        "Density (ppl/sqmi)":     [density_scenarios[l] for l in scenario_labels],
        "Proj. cost/trip ($)":    [round(projected_cpt[l], 2) for l in scenario_labels],
        "Proj. farebox rec. (%)": [round(projected_fb[l] * 100, 1) for l in scenario_labels],
        "vs DDOT today ($/trip)": [round(projected_cpt[l] - ddot_row["cost_per_trip"], 2)
                                    for l in scenario_labels],
    })
    print(proj_table.to_string(index=False))

    # ── STEP 8: EXPORT ───────────────────────────────────────────────────────────
    
    print("\nExporting benchmark_clean.csv...")
    # Add projection columns to the main dataframe for use in synthetic control
    df["projected_cpt_at_density"] = df["uza_density"].apply(
        lambda d: 10 ** (slope * np.log10(max(d, 1)) + intercept)
        if pd.notna(d) else np.nan
    )
    df["cpt_gap_vs_nyc"] = df["cost_per_trip"] - nyc_row["cost_per_trip"]
    df["cpt_gap_vs_projection"] = df["cost_per_trip"] - df["projected_cpt_at_density"]
    
    df.to_csv(f"{CLEANED_DIR}benchmark_clean.csv", index=False)
    print("  benchmark_clean.csv — ready for ntd_synthetic_control.py")
    print("\nDone.")

if __name__ == "__main__":
    main()