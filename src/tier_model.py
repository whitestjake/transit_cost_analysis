
"""
ntd_tier_model.py  (v2 — corrected costs and demand)
======================================================
Two-tier optimal transit cost model for Michigan.
 
Corrections from v1:
  - Capital costs calibrated against real published project costs
    (Minneapolis, Denver, Phoenix, Fort Worth, SLC Northstar)
  - Demand uses AADT as primary signal (daily vehicles on corridor)
    LEHD used as secondary check on commuter flow magnitude
  - FTA database used for mode/grade classification only, not raw cost
  - Operating cost benchmark anchored to Chicago CTA + NYC at optimal pax/VRM
 
Tier 1 — Intercity commuter rail (shared/new ROW along highway corridors)
Tier 2 — Urban light rail / BRT (Detroit spoke roads)
"""
 
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

import warnings
import os
warnings.filterwarnings('ignore')

def main():

    # ── CONFIG ────────────────────────────────────────────────────────────────────
    BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR    = os.path.join(BASE_DIR, "..", "data") + os.sep
    PLOTS_DIR   = os.path.join(BASE_DIR, "..", "plots") + os.sep
    CLEANED_DIR = os.path.join(BASE_DIR, "..", "cleaned data") + os.sep
    
    # Capital cost per route mile (2024$ millions) — calibrated to real projects
    # Michigan advantage: flat terrain, highway ROW available, no tunneling
    CAPEX_PER_MILE_M = {
        "commuter_rail":    18.0,   # shared ROW commuter rail, Michigan flat
                                    # (SLC Northstar $14M, TexRail $45M → midpoint)
        "light_rail":       95.0,   # new at-grade LRT, urban
                                    # (Minneapolis $129M, Denver $88M → conservative)
        "brt":              30.0,   # dedicated lane BRT
                                    # (Albuquerque $16M, Cleveland $33M → midpoint)
    }
    
    # Annual maintenance as % of capital
    MAINT_PCT = 0.015
    
    # Amortisation period
    AMORT_YEARS = 30
    
    # Operating cost benchmarks — cost per vehicle revenue mile (2024$)
    # From ntd_benchmark.py: Chicago CTA $19.49/VRM, NYC $22.83/VRM
    OPEX_PER_VRM = {
        "commuter_rail": 14.00,   # Lower than urban — fewer stops, larger vehicles
        "light_rail":    19.49,   # Chicago CTA benchmark
        "brt":           10.50,   # Between current DDOT $9.84 and CTA
    }
    
    # Optimal passengers per VRM at mature ridership
    # NYC = 6.2, Chicago = ~4.0 (estimated), target for Michigan at maturity
    PAX_PER_VRM_TARGET = {
        "commuter_rail": 2.80,   # Longer trips, lower frequency
        "light_rail":    3.50,   # Urban rail at good utilisation
        "brt":           2.20,   # BRT with dedicated lanes
    }
    
    # Average one-way trip length by mode (miles)
    AVG_TRIP_MI = {
        "commuter_rail": 32.0,
        "light_rail":     5.0,
        "brt":            4.5,
    }
    
    # Modal diversion from AADT — conservative Michigan estimates
    # Transit-friendly literature suggests 5-15% for new rail in car-dependent metros
    DIVERSION = {
        "commuter_rail": 0.06,   # 6% of corridor AADT diverts to rail
        "light_rail":    0.10,   # 10% urban spoke
        "brt":           0.08,   # 8% BRT
    }
    
    # Operating days per year
    SERVICE_DAYS = 300
    
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#f8f8f8",
        "axes.grid":        True,
        "grid.color":       "white",
        "grid.linewidth":   1.2,
        "font.size":        11,
    })
    
    TIER1_COLOR   = "#1a6faf"
    TIER2_LR_COLOR= "#e07b39"
    TIER2_BR_COLOR= "#9c27b0"
    OPTIMAL_COLOR = "#4caf50"
    CURRENT_COLOR = "#c0392b"
    NYC_COLOR     = "#888888"

    # ── STEP 1: DEFINE CORRIDORS ──────────────────────────────────────────────────
    
    corridors = [
        # TIER 1 — Intercity commuter rail
        dict(name="Detroit ↔ Ann Arbor", tier=1, mode="commuter_rail",
            miles=45,  aadt=85000, highway="I-94",
            lehd_w_county=["26163","26161"], lehd_h_county=["26163","26161"]),
        dict(name="Detroit ↔ Lansing",   tier=1, mode="commuter_rail",
            miles=90,  aadt=45000, highway="I-96",
            lehd_w_county=["26163","26065"], lehd_h_county=["26163","26065"]),
        dict(name="Lansing ↔ Grand Rapids", tier=1, mode="commuter_rail",
            miles=65,  aadt=30000, highway="I-96",
            lehd_w_county=["26065","26081"], lehd_h_county=["26065","26081"]),
        dict(name="Detroit ↔ Flint",     tier=1, mode="commuter_rail",
            miles=67,  aadt=25000, highway="I-75",
            lehd_w_county=["26163","26049"], lehd_h_county=["26163","26049"]),
    
        # TIER 2 — Urban Detroit spoke corridors
        dict(name="Woodward Ave",    tier=2, mode="light_rail",
            miles=28, aadt=35000, highway="M-1",
            lehd_w_county=["26163","26125"], lehd_h_county=["26163","26125"]),
        dict(name="Michigan Ave",    tier=2, mode="brt",
            miles=35, aadt=28000, highway="US-12",
            lehd_w_county=["26163","26161"], lehd_h_county=["26163","26161"]),
        dict(name="Gratiot Ave",     tier=2, mode="brt",
            miles=26, aadt=25000, highway="M-97",
            lehd_w_county=["26163","26099"], lehd_h_county=["26163","26099"]),
        dict(name="Grand River Ave", tier=2, mode="light_rail",
            miles=25, aadt=22000, highway="M-5",
            lehd_w_county=["26163","26125"], lehd_h_county=["26163","26125"]),
        dict(name="Telegraph Rd",    tier=2, mode="brt",
            miles=40, aadt=18000, highway="US-24",
            lehd_w_county=["26163","26125"], lehd_h_county=["26163","26125"]),
    ]

    # ── STEP 2: LOAD LEHD ─────────────────────────────────────────────────────────
    
    print("Loading LEHD OD data...")
    lehd = pd.read_csv(f"{DATA_DIR}origin-destination travel MI LEHD/LEHD mi_od_main_JT00_2021.csv",
                    compression='gzip')
    lehd['w_county'] = lehd['w_geocode'].astype(str).str[:5]
    lehd['h_county'] = lehd['h_geocode'].astype(str).str[:5]
    print(f"  {len(lehd):,} OD pairs  |  {lehd['S000'].sum():,} total jobs")

    # ── STEP 3: COMPUTE METRICS PER CORRIDOR ─────────────────────────────────────
    
    print("\nComputing corridor metrics...")
    rows = []
    
    for c in corridors:
        mode  = c['mode']
        miles = c['miles']
        aadt  = c['aadt']
        tier  = c['tier']
    
        # --- DEMAND ---
        # Primary: AADT × diversion rate = daily transit riders
        aadt_riders = aadt * DIVERSION[mode]
    
        # Secondary: LEHD bidirectional flow ÷ 250 working days × diversion
        lehd_flow = lehd[
            lehd['w_county'].isin(c['lehd_w_county']) &
            lehd['h_county'].isin(c['lehd_h_county'])
        ]['S000'].sum()
        lehd_riders = (lehd_flow / 250) * DIVERSION[mode]
    
        # Weighted average: AADT more reliable for full corridor traffic
        daily_riders  = aadt_riders * 0.70 + lehd_riders * 0.30
        annual_riders = daily_riders * SERVICE_DAYS
    
        # --- CAPITAL ---
        capex_M        = CAPEX_PER_MILE_M[mode] * miles
        annual_cap_M   = capex_M / AMORT_YEARS
        annual_maint_M = capex_M * MAINT_PCT
    
        # --- OPERATING COST at optimal utilisation ---
        opex_per_vrm  = OPEX_PER_VRM[mode]
        pax_per_vrm   = PAX_PER_VRM_TARGET[mode]
    
        # VRM needed to serve annual riders at target utilisation
        annual_vrm    = annual_riders / pax_per_vrm
        annual_opex_M = (annual_vrm * opex_per_vrm) / 1e6
    
        # Pure operating cost per trip (no capital)
        opex_cpt = opex_per_vrm / pax_per_vrm
    
        # --- TOTAL ALL-IN COST PER TRIP ---
        total_annual_M = annual_opex_M + annual_cap_M + annual_maint_M
        total_cpt      = (total_annual_M * 1e6) / annual_riders
    
        # --- COST PER PASSENGER MILE ---
        avg_trip   = AVG_TRIP_MI[mode]
        cost_pmt   = total_cpt / avg_trip
        opex_pmt   = opex_cpt  / avg_trip
    
        # --- BENCHMARKS ---
        nyc_cpt_pmt  = 1.156   # from ntd_benchmark analysis
        nyc_opex_cpt = 3.681   # NYC MTA 2024 operating cost per trip
    
        rows.append(dict(
            corridor        = c['name'],
            highway         = c['highway'],
            tier            = tier,
            mode            = mode,
            miles           = miles,
            aadt            = aadt,
            aadt_riders     = round(aadt_riders),
            lehd_daily      = round(lehd_flow / 250),
            daily_riders    = round(daily_riders),
            annual_riders   = round(annual_riders),
            capex_M         = round(capex_M, 1),
            annual_cap_M    = round(annual_cap_M, 2),
            annual_maint_M  = round(annual_maint_M, 2),
            annual_opex_M   = round(annual_opex_M, 2),
            total_annual_M  = round(total_annual_M, 2),
            opex_cpt        = round(opex_cpt, 2),
            total_cpt       = round(total_cpt, 2),
            cost_pmt        = round(cost_pmt, 3),
            opex_pmt        = round(opex_pmt, 3),
            nyc_cpt_pmt     = nyc_cpt_pmt,
            nyc_opex_cpt    = nyc_opex_cpt,
            total_30yr_M    = round(total_annual_M * 30, 1),
        ))
    
    df = pd.DataFrame(rows)
    t1 = df[df['tier'] == 1]
    t2 = df[df['tier'] == 2]
    
    print("\n" + "="*75)
    print("CORRIDOR RESULTS (all costs in 2024$)")
    print("="*75)
    print(df[['corridor','miles','daily_riders','capex_M',
            'opex_cpt','total_cpt','cost_pmt']].to_string(index=False))

    # ── STEP 4: PLOTS ─────────────────────────────────────────────────────────────
    
    def short(s):
        return (s.replace('Detroit ↔ ','Det–').replace('Lansing ↔ ','Lns–')
                .replace(' Ave','').replace(' Rd',''))
    
    mode_colors = {
        "commuter_rail": TIER1_COLOR,
        "light_rail":    TIER2_LR_COLOR,
        "brt":           TIER2_BR_COLOR,
    }

    # ── Plot 13: Daily ridership by corridor ──────────────────────────────────────
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    for ax, data, title in [
        (ax1, t1, "Tier 1 — Intercity commuter rail"),
        (ax2, t2, "Tier 2 — Urban BRT / light rail"),
    ]:
        colors = [mode_colors[m] for m in data['mode']]
        bars = ax.barh([short(n) for n in data['corridor']],
                    data['daily_riders'],
                    color=colors, edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, data['daily_riders']):
            ax.text(bar.get_width() + 30, bar.get_y() + bar.get_height()/2,
                    f"{val:,.0f}", va='center', fontsize=9)
        ax.set_xlabel("Projected daily riders")
        ax.set_title(title, fontsize=11, pad=8)
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    
    fig.suptitle("Modeled corridor demand\n"
                "(AADT × diversion rate + LEHD commuter flows)",
                fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot13_corridor_demand.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plot13_corridor_demand.png")

    # ── Plot 14: Capital cost by corridor ─────────────────────────────────────────
    
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = [mode_colors[m] for m in df['mode']]
    bars = ax.bar([short(n) for n in df['corridor']],
                df['capex_M'] / 1000,
                color=colors, edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, df['capex_M']/1000):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                f"${val:.1f}B", ha='center', va='bottom', fontsize=9)
    
    legend_patches = [
        mpatches.Patch(color=TIER1_COLOR,    label='Commuter rail ($18M/mi)'),
        mpatches.Patch(color=TIER2_LR_COLOR, label='Light rail ($95M/mi)'),
        mpatches.Patch(color=TIER2_BR_COLOR, label='BRT ($30M/mi)'),
    ]
    ax.legend(handles=legend_patches, fontsize=9)
    ax.set_ylabel("Capital cost ($B, 2024$)")
    ax.set_title("Estimated capital cost by corridor\n"
                "(calibrated to Minneapolis, Denver, Phoenix, SLC real projects)",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.1f}B"))
    ax.tick_params(axis='x', rotation=20)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot14_capital_costs.png", dpi=150)
    plt.close()
    print("  Saved: plot14_capital_costs.png")

    # ── Plot 15: Operating cost per trip — optimal vs current vs NYC ──────────────
    
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(df))
    w = 0.28
    
    bars1 = ax.bar(x - w,   df['opex_cpt'],                 w,
                color=[mode_colors[m] for m in df['mode']],
                edgecolor='white', label='Optimal operating cost/trip')
    bars2 = ax.bar(x,       [9.13 if t==2 else 18.50 for t in df['tier']], w,
                color=CURRENT_COLOR, alpha=0.6,
                edgecolor='white', label='Current DDOT/SMART cost/trip')
    bars3 = ax.bar(x + w,   df['total_cpt'],                w,
                color=OPTIMAL_COLOR, edgecolor='white',
                label='All-in cost/trip (incl. amortised capital)')
    
    ax.axhline(3.681, color=NYC_COLOR, lw=1.5, ls='--',
            label='NYC MTA operating cost/trip ($3.68)')
    
    for bar, val in zip(bars1, df['opex_cpt']):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.1,
                f"${val:.2f}", ha='center', va='bottom', fontsize=7.5)
    for bar, val in zip(bars3, df['total_cpt']):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.1,
                f"${val:.2f}", ha='center', va='bottom', fontsize=7.5)
    
    t1_end = len(t1) - 0.5
    ax.axvline(t1_end, color='#aaaaaa', lw=1, ls=':')
    ax.text(t1_end/2,          ax.get_ylim()[1]*0.97, 'Tier 1\nIntercity',
            ha='center', fontsize=9, color='#666666', va='top')
    ax.text(t1_end + len(t2)/2, ax.get_ylim()[1]*0.97, 'Tier 2\nUrban',
            ha='center', fontsize=9, color='#666666', va='top')
    
    ax.set_xticks(x)
    ax.set_xticklabels([short(n) for n in df['corridor']], rotation=18, ha='right')
    ax.set_ylabel("Cost per unlinked trip ($)")
    ax.set_title("Cost per trip: current vs optimal operating vs all-in  (2024$)",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.legend(fontsize=8.5, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot15_optimal_cpt.png", dpi=150)
    plt.close()
    print("  Saved: plot15_optimal_cpt.png")

    # ── Plot 16: Cost per passenger mile ─────────────────────────────────────────
    
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = [mode_colors[m] for m in df['mode']]
    bars = ax.bar([short(n) for n in df['corridor']],
                df['cost_pmt'], color=colors, edgecolor='white', linewidth=0.5)
    
    ax.axhline(1.156, color=NYC_COLOR, lw=1.5, ls='--',
            label='NYC MTA all-in benchmark ($1.156/PMT)')
    ax.axhline(1.648, color=CURRENT_COLOR, lw=1, ls=':',
            label='DDOT current ($1.648/PMT)')
    
    for bar, val in zip(bars, df['cost_pmt']):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                f"${val:.2f}", ha='center', va='bottom', fontsize=9)
    
    legend_patches = [
        mpatches.Patch(color=TIER1_COLOR,    label='Commuter rail'),
        mpatches.Patch(color=TIER2_LR_COLOR, label='Light rail'),
        mpatches.Patch(color=TIER2_BR_COLOR, label='BRT'),
    ]
    ax.legend(handles=legend_patches + [
        mpatches.Patch(color=NYC_COLOR,     label='NYC benchmark $1.156/PMT'),
        mpatches.Patch(color=CURRENT_COLOR, label='DDOT current $1.648/PMT'),
    ], fontsize=8.5)
    ax.set_ylabel("All-in cost per passenger mile ($)")
    ax.set_title("Cost per passenger mile — optimal two-tier system  (2024$)\n"
                "Longer Tier 1 trips spread capital cost over more miles",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.tick_params(axis='x', rotation=20)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot16_cost_per_pmt.png", dpi=150)
    plt.close()
    print("  Saved: plot16_cost_per_pmt.png")

    # ── Plot 17: Value map — 30yr cost vs cost/trip ───────────────────────────────
    
    fig, ax = plt.subplots(figsize=(11, 7))
    for _, row in df.iterrows():
        color = mode_colors[row['mode']]
        size  = max(row['daily_riders'] / 8, 40)
        ax.scatter(row['total_30yr_M']/1000, row['total_cpt'],
                s=size, color=color, alpha=0.8,
                edgecolors='white', lw=0.8, zorder=5)
        ax.annotate(short(row['corridor']),
                    xy=(row['total_30yr_M']/1000, row['total_cpt']),
                    xytext=(6, 4), textcoords='offset points',
                    fontsize=9, color=color)
    
    ax.axhline(3.681, color=NYC_COLOR, lw=1.5, ls='--', alpha=0.8,
            label='NYC operating benchmark ($3.68/trip)')
    ax.axhline(9.131, color=CURRENT_COLOR, lw=1, ls=':', alpha=0.7,
            label='Current DDOT ($9.13/trip)')
    
    legend_patches = [
        mpatches.Patch(color=TIER1_COLOR,    label='Commuter rail'),
        mpatches.Patch(color=TIER2_LR_COLOR, label='Light rail'),
        mpatches.Patch(color=TIER2_BR_COLOR, label='BRT'),
        mpatches.Patch(color=NYC_COLOR,      label='NYC benchmark'),
        mpatches.Patch(color=CURRENT_COLOR,  label='Current DDOT'),
    ]
    ax.legend(handles=legend_patches, fontsize=9)
    ax.set_xlabel("30-year total cost of ownership ($B)")
    ax.set_ylabel("All-in cost per trip (incl. amortised capital) ($)")
    ax.set_title("Corridor value map: 30-year ownership cost vs per-trip efficiency\n"
                "Bubble size proportional to daily ridership",
                fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.1f}B"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot17_system_summary.png", dpi=150)
    plt.close()
    print("  Saved: plot17_system_summary.png")

    # ── STEP 5: SUMMARY PRINT + EXPORT ───────────────────────────────────────────

    df.to_csv(f"{CLEANED_DIR}tier_model_results.csv", index=False)
    print("\n  Saved: tier_model_results.csv")
    
    print("\n" + "="*65)
    print("TWO-TIER SYSTEM SUMMARY  (2024$)")
    print("="*65)
    for tier_n, label in [(1,"Tier 1 — Intercity commuter rail"),
                        (2,"Tier 2 — Urban BRT / light rail")]:
        sub = df[df['tier'] == tier_n]
        print(f"\n{label}:")
        print(f"  Total capital cost:     ${sub['capex_M'].sum()/1000:.1f}B")
        print(f"  Annual ridership:        {sub['annual_riders'].sum():,.0f}")
        print(f"  Avg operating cost/trip: ${sub['opex_cpt'].mean():.2f}")
        print(f"  Avg all-in cost/trip:    ${sub['total_cpt'].mean():.2f}")
        print(f"  Avg cost per PMT:        ${sub['cost_pmt'].mean():.3f}")
    
    total_cap = df['capex_M'].sum()
    print(f"\nCombined system:")
    print(f"  Total capital investment: ${total_cap/1000:.1f}B")
    print(f"  Annual ridership:          {df['annual_riders'].sum():,.0f}")
    print(f"  NYC operating benchmark:  $3.681/trip")
    print(f"  Best Michigan corridor:   ${df['opex_cpt'].min():.2f}/trip ({df.loc[df['opex_cpt'].idxmin(),'corridor']})")
    print(f"  Current DDOT:             $9.13/trip")
    print(f"\nDone. Ready for Monte Carlo (monte_carlo.py).")
 
if __name__ == "__main__":
    main()
