
"""
ntd_monte_carlo.py
===================
Step 5 in the Michigan transit analysis pipeline.
Reads from tier_model_results.csv produced by ntd_tier_model.py.
 
Runs a 30-year system-level NPV Monte Carlo simulation for the
combined Michigan two-tier transit network.
 
Uncertain inputs (sampled each iteration):
  - Construction cost overrun factor  (historically 20-80% over budget)
  - Ridership growth rate             (depends on TOD, fuel prices, adoption)
  - Operating cost inflation          (labour, energy)
  - Discount rate                     (public infrastructure standard range)
  - Modal diversion at maturity       (how many car trips actually shift)
 
Outputs:
  - NPV distribution over 10,000 simulations
  - Breakeven ridership and year analysis
  - Sensitivity tornado chart (which inputs drive uncertainty most)
  - Cost per trip trajectory over 30 years (median + uncertainty band)
  - Comparison: transit NPV vs equivalent highway investment
 
Outputs:
  monte_carlo_results.csv
  plot18_npv_distribution.png
  plot19_cost_trajectory.png
  plot20_sensitivity_tornado.png
  plot21_breakeven.png
  plot22_transit_vs_highway.png
"""
 
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

from scipy import stats

import warnings
import os

warnings.filterwarnings('ignore')

def main():

    # ── CONFIG ────────────────────────────────────────────────────────────────────
    
    BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR    = os.path.join(BASE_DIR, "..", "data") + os.sep
    PLOTS_DIR   = os.path.join(BASE_DIR, "..", "plots") + os.sep
    CLEANED_DIR = os.path.join(BASE_DIR, "..", "cleaned data") + os.sep
    
    N_SIMS    = 10_000
    N_YEARS   = 30
    SEED      = 42
    rng       = np.random.default_rng(SEED)
    
    # Base case values from tier_model_results.csv
    BASE_CAPEX_M        = 12_870.0    # total capital cost ($M)
    BASE_ANNUAL_OPEX_M  =   646.9     # total annual system cost at year 1 ($M)
    BASE_ANNUAL_RIDERS  = 4_884_839   # year 1 annual ridership
    NYC_OPEX_CPT        =     3.681   # NYC operating benchmark ($/trip)
    CURRENT_DDOT_CPT    =     9.130   # current DDOT cost/trip
    
    # Car ownership cost per rider-trip for comparison
    # AAA 2025: $11,577/yr ÷ ~15,000 miles ÷ average 1.08 occupancy × avg trip 8mi
    CAR_COST_PER_TRIP   =    12.50    # all-in including infrastructure subsidy
    
    # Social cost of carbon saved per car trip displaced (EPA SCC $51/tonne, ~0.4kg CO2/mile)
    # avg 8 mile trip displaced = 0.4kg × 8 / 1000 × $51 = ~$0.16/trip
    CARBON_BENEFIT_PER_TRIP = 0.16
    
    # Discount rate for NPV (public infrastructure standard)
    # OMB recommends 3-7% for public projects
    BASE_DISCOUNT_RATE  = 0.05
    
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#f8f8f8",
        "axes.grid":        True,
        "grid.color":       "white",
        "grid.linewidth":   1.2,
        "font.size":        11,
    })
    
    DIST_COLOR    = "#1a6faf"
    MEDIAN_COLOR  = "#e07b39"
    NYC_COLOR     = "#c0392b"
    HIGHWAY_COLOR = "#9c27b0"
    BAND_COLOR    = "#5ba3d9"

    # ── STEP 1: LOAD TIER MODEL RESULTS ──────────────────────────────────────────
    
    print("Loading tier model results...")
    df = pd.read_csv(f"{CLEANED_DIR}tier_model_results.csv")
    print(f"  {len(df)} corridors  |  "
        f"${df['capex_M'].sum()/1000:.1f}B capital  |  "
        f"{df['annual_riders'].sum():,.0f} annual riders")

    # ── STEP 2: DEFINE UNCERTAINTY DISTRIBUTIONS ─────────────────────────────────
    # Each uncertain input is drawn from a distribution per simulation
    
    print("\nDefining uncertainty distributions...")
    
    # 1. Construction cost overrun factor
    #    FTA mega-project research: median overrun ~40%, range 0-120%
    #    Log-normal: most projects slightly over, some massively over
    capex_overrun_mu    = np.log(1.35)    # median 35% over budget
    capex_overrun_sigma = 0.30            # ~68% of outcomes within 1.06x-1.73x
    
    # 2. Year-1 ridership realisation
    #    New transit systems typically open at 60-90% of forecasted ridership
    #    (FTA post-opening reviews show average 75% of forecast in year 1)
    ridership_y1_mu    = 0.75
    ridership_y1_sigma = 0.12
    
    # 3. Annual ridership growth rate (years 2-30)
    #    As network matures and TOD develops: historical range 1-5%/yr
    #    Triangular distribution: min=0%, mode=2.5%, max=6%
    ridership_growth_min  = 0.00
    ridership_growth_mode = 0.025
    ridership_growth_max  = 0.060
    
    # 4. Operating cost inflation (annual)
    #    Transit labour + energy inflation historically 2-5%/yr
    opex_inflation_mu    = 0.030
    opex_inflation_sigma = 0.010
    
    # 5. Discount rate
    #    OMB range 3-7%; triangular around 5%
    discount_min  = 0.03
    discount_mode = 0.05
    discount_max  = 0.07
    
    # 6. Fare recovery rate at maturity (year 10+)
    #    Michigan target: improve from current 6-7% toward 15-25%
    #    (density model projected 15% at current Detroit density)
    fare_recovery_mu    = 0.15
    fare_recovery_sigma = 0.05
    
    distributions = {
        "Construction overrun":  f"LogNormal(μ={np.exp(capex_overrun_mu):.2f}, σ={capex_overrun_sigma})",
        "Year-1 ridership rate": f"Normal({ridership_y1_mu:.0%}, σ={ridership_y1_sigma:.0%})",
        "Ridership growth/yr":   f"Triangular({ridership_growth_min:.0%}, {ridership_growth_mode:.1%}, {ridership_growth_max:.0%})",
        "OpEx inflation/yr":     f"Normal({opex_inflation_mu:.1%}, σ={opex_inflation_sigma:.1%})",
        "Discount rate":         f"Triangular({discount_min:.0%}, {discount_mode:.0%}, {discount_max:.0%})",
        "Fare recovery (yr10+)": f"Normal({fare_recovery_mu:.0%}, σ={fare_recovery_sigma:.0%})",
    }
    for k, v in distributions.items():
        print(f"  {k:<28} {v}")
        
    # ── STEP 3: RUN MONTE CARLO ───────────────────────────────────────────────────
    
    print(f"\nRunning {N_SIMS:,} simulations × {N_YEARS} years...")
    
    # Pre-sample all random inputs
    capex_overrun   = rng.lognormal(capex_overrun_mu, capex_overrun_sigma, N_SIMS)
    ridership_y1    = np.clip(rng.normal(ridership_y1_mu, ridership_y1_sigma, N_SIMS), 0.3, 1.2)
    ridership_growth= rng.triangular(ridership_growth_min, ridership_growth_mode,
                                    ridership_growth_max, N_SIMS)
    opex_inflation  = np.clip(rng.normal(opex_inflation_mu, opex_inflation_sigma, N_SIMS), 0, 0.10)
    discount_rate   = rng.triangular(discount_min, discount_mode, discount_max, N_SIMS)
    fare_recovery   = np.clip(rng.normal(fare_recovery_mu, fare_recovery_sigma, N_SIMS), 0.03, 0.40)
    
    # Results arrays
    npv_transit     = np.zeros(N_SIMS)    # NPV of transit investment
    cpt_by_year     = np.zeros((N_SIMS, N_YEARS))  # cost/trip each year
    riders_by_year  = np.zeros((N_SIMS, N_YEARS))
    breakeven_year  = np.full(N_SIMS, N_YEARS + 1, dtype=float)  # yr cpt < car cost
    
    for i in range(N_SIMS):
        r       = discount_rate[i]
        g       = ridership_growth[i]
        infl    = opex_inflation[i]
        fr      = fare_recovery[i]
        co      = capex_overrun[i]
    
        # Actual capital outlay (overrun applied)
        actual_capex_M = BASE_CAPEX_M * co
    
        # Upfront capital cost — treated as negative benefit at year 0
        pv_capex = -actual_capex_M * 1e6
    
        pv_net_benefits = 0.0
    
        for yr in range(1, N_YEARS + 1):
    
            # Ridership this year
            if yr == 1:
                riders = BASE_ANNUAL_RIDERS * ridership_y1[i]
            else:
                riders = riders_by_year[i, yr - 2] * (1 + g)
    
            # Cap ridership at realistic ceiling
            # Detroit metro total commuters ~1.5M — cap at 20% transit mode share
            riders = min(riders, 1_500_000 * 0.20 * 300)
            riders_by_year[i, yr - 1] = riders
    
            # Operating cost this year (inflates annually)
            annual_opex_M = BASE_ANNUAL_OPEX_M * ((1 + infl) ** yr)
    
            # Fare revenue offsets operating cost
            # Fare revenue = riders × avg fare ($2.50 base, grows with inflation)
            avg_fare = 2.50 * ((1 + 0.02) ** yr)
            fare_rev_M = (riders * avg_fare) / 1e6
    
            # Net operating cost after fares
            net_opex_M = max(annual_opex_M - fare_rev_M, annual_opex_M * (1 - fr))
    
            # Annual maintenance cost (1.5% of actual capex)
            maint_M = actual_capex_M * 0.015
    
            # Total annual system cost
            total_cost_M = net_opex_M + maint_M
    
            # Cost per trip this year
            cpt = (total_cost_M * 1e6) / riders if riders > 0 else 999
            cpt_by_year[i, yr - 1] = cpt
    
            # Benefit: car trips displaced × (car cost/trip - transit fare)
            # Each transit rider replaces one car trip per service day
            car_trips_displaced = riders
            gross_benefit_M = (car_trips_displaced *
                            (CAR_COST_PER_TRIP + CARBON_BENEFIT_PER_TRIP)) / 1e6
    
            # Net benefit this year = gross benefit - net operating cost - maintenance
            net_benefit_M = gross_benefit_M - total_cost_M
    
            # Discount to present value
            pv_net_benefits += (net_benefit_M * 1e6) / ((1 + r) ** yr)
    
            # Track breakeven year (when cpt drops below car cost equivalent)
            if cpt < CAR_COST_PER_TRIP and breakeven_year[i] == N_YEARS + 1:
                breakeven_year[i] = yr
    
        npv_transit[i] = pv_capex + pv_net_benefits
    
    # Convert NPV to $B
    npv_B = npv_transit / 1e9
    
    print(f"\nSimulation complete.")
    print(f"  Median NPV:    ${np.median(npv_B):+.1f}B")
    print(f"  Mean NPV:      ${np.mean(npv_B):+.1f}B")
    print(f"  5th pct NPV:   ${np.percentile(npv_B,5):+.1f}B")
    print(f"  95th pct NPV:  ${np.percentile(npv_B,95):+.1f}B")
    print(f"  P(NPV > 0):    {(npv_B > 0).mean():.1%}")
    print(f"  Median breakeven year: {np.median(breakeven_year[breakeven_year <= N_YEARS]):.0f}")

    # ── STEP 4: PLOT 18 — NPV DISTRIBUTION ───────────────────────────────────────
    
    print("\nGenerating plots...")
    
    fig, ax = plt.subplots(figsize=(11, 6))
    
    # Histogram
    n, bins, patches = ax.hist(npv_B, bins=80, color=DIST_COLOR,
                                edgecolor='white', linewidth=0.3, alpha=0.85)
    
    # Colour negative bars red
    for patch, left in zip(patches, bins[:-1]):
        if left < 0:
            patch.set_facecolor('#c0392b')
            patch.set_alpha(0.7)
    
    # Percentile lines
    for pct, ls, lbl in [(5,'--','5th pct'), (50,'-','Median'), (95,'--','95th pct')]:
        val = np.percentile(npv_B, pct)
        ax.axvline(val, color=MEDIAN_COLOR if pct==50 else '#888888',
                lw=2 if pct==50 else 1.2, ls=ls,
                label=f"{lbl}: ${val:+.1f}B")
    
    ax.axvline(0, color='black', lw=1, ls=':')
    
    # Annotation: probability positive
    p_pos = (npv_B > 0).mean()
    ax.text(0.97, 0.95, f"P(NPV > 0) = {p_pos:.1%}",
            transform=ax.transAxes, ha='right', va='top', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                    edgecolor='#cccccc', alpha=0.9))
    
    ax.set_xlabel("30-year system NPV ($B, 2024$)", fontsize=11)
    ax.set_ylabel("Frequency (simulations)", fontsize=11)
    ax.set_title(f"30-year NPV distribution — Michigan two-tier transit system\n"
                f"({N_SIMS:,} Monte Carlo simulations, 5% base discount rate)",
                fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}B"))
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot18_npv_distribution.png", dpi=150)
    plt.close()
    print("  Saved: plot18_npv_distribution.png")

    # ── STEP 5: PLOT 19 — COST PER TRIP TRAJECTORY ───────────────────────────────
    
    years = np.arange(1, N_YEARS + 1)
    cpt_median = np.median(cpt_by_year, axis=0)
    cpt_p5     = np.percentile(cpt_by_year, 5,  axis=0)
    cpt_p25    = np.percentile(cpt_by_year, 25, axis=0)
    cpt_p75    = np.percentile(cpt_by_year, 75, axis=0)
    cpt_p95    = np.percentile(cpt_by_year, 95, axis=0)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.fill_between(years, cpt_p5,  cpt_p95, alpha=0.12, color=BAND_COLOR,
                    label='5th–95th percentile')
    ax.fill_between(years, cpt_p25, cpt_p75, alpha=0.25, color=BAND_COLOR,
                    label='25th–75th percentile')
    ax.plot(years, cpt_median, color=DIST_COLOR, lw=2.5,
            label='Median cost/trip', zorder=5)
    
    # Reference lines
    ax.axhline(CAR_COST_PER_TRIP, color=HIGHWAY_COLOR, lw=1.5, ls='--',
            label=f'Car all-in cost/trip (${CAR_COST_PER_TRIP:.2f})')
    ax.axhline(NYC_OPEX_CPT, color=NYC_COLOR, lw=1.5, ls=':',
            label=f'NYC operating benchmark (${NYC_OPEX_CPT:.2f})')
    ax.axhline(CURRENT_DDOT_CPT, color='#888888', lw=1, ls=':',
            label=f'Current DDOT (${CURRENT_DDOT_CPT:.2f})')
    
    # Shade the region where transit beats car cost
    cross_yr = next((y for y, c in zip(years, cpt_median)
                    if c < CAR_COST_PER_TRIP), None)
    if cross_yr:
        ax.axvline(cross_yr, color=MEDIAN_COLOR, lw=1.5, ls='--', alpha=0.7)
        ax.text(cross_yr + 0.3, cpt_median[cross_yr-1] + 2,
                f"Median crossover\nyear {cross_yr}",
                fontsize=9, color=MEDIAN_COLOR)
    
    ax.set_xlabel("Year of operation")
    ax.set_ylabel("All-in cost per trip ($)")
    ax.set_title("Cost per trip trajectory over 30 years\n"
                "As ridership grows, capital cost is spread over more trips",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_xlim(1, N_YEARS)
    ax.set_ylim(0, min(cpt_p95[0] * 1.1, 500))
    ax.legend(fontsize=9, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot19_cost_trajectory.png", dpi=150)
    plt.close()
    print("  Saved: plot19_cost_trajectory.png")

    # ── STEP 6: PLOT 20 — SENSITIVITY TORNADO ────────────────────────────────────
    # One-at-a-time sensitivity: hold all inputs at base, vary one at a time
    # Measure change in median NPV
    
    print("  Computing sensitivity analysis...")
    
    base_inputs = {
        "capex_overrun":    1.35,
        "ridership_y1":     0.75,
        "ridership_growth": 0.025,
        "opex_inflation":   0.030,
        "discount_rate":    0.050,
        "fare_recovery":    0.15,
    }
    
    # Low and high values for each input (±1 standard deviation or range)
    input_ranges = {
        "capex_overrun":    (1.05, 1.80),
        "ridership_y1":     (0.55, 0.95),
        "ridership_growth": (0.005, 0.050),
        "opex_inflation":   (0.015, 0.045),
        "discount_rate":    (0.030, 0.070),
        "fare_recovery":    (0.08, 0.25),
    }
    
    input_labels = {
        "capex_overrun":    "Construction cost overrun",
        "ridership_y1":     "Year-1 ridership realisation",
        "ridership_growth": "Annual ridership growth rate",
        "opex_inflation":   "Operating cost inflation",
        "discount_rate":    "Discount rate",
        "fare_recovery":    "Fare recovery at maturity",
    }
    
    def run_single(inputs):
        """Run one deterministic scenario with given inputs."""
        co   = inputs['capex_overrun']
        ry1  = inputs['ridership_y1']
        g    = inputs['ridership_growth']
        infl = inputs['opex_inflation']
        r    = inputs['discount_rate']
        fr   = inputs['fare_recovery']
    
        actual_capex_M = BASE_CAPEX_M * co
        pv = -actual_capex_M * 1e6
        riders = BASE_ANNUAL_RIDERS * ry1
    
        for yr in range(1, N_YEARS + 1):
            if yr > 1:
                riders = riders * (1 + g)
            riders = min(riders, 1_500_000 * 0.20 * 300)
            annual_opex_M = BASE_ANNUAL_OPEX_M * ((1 + infl) ** yr)
            avg_fare = 2.50 * ((1 + 0.02) ** yr)
            fare_rev_M = (riders * avg_fare) / 1e6
            net_opex_M = max(annual_opex_M - fare_rev_M, annual_opex_M * (1 - fr))
            maint_M = actual_capex_M * 0.015
            total_cost_M = net_opex_M + maint_M
            gross_benefit_M = (riders * (CAR_COST_PER_TRIP + CARBON_BENEFIT_PER_TRIP)) / 1e6
            net_benefit_M = gross_benefit_M - total_cost_M
            pv += (net_benefit_M * 1e6) / ((1 + r) ** yr)
        return pv / 1e9
    
    base_npv = run_single(base_inputs)
    
    low_impacts  = []
    high_impacts = []
    labels       = []
    
    for key in input_ranges:
        lo, hi = input_ranges[key]
        inputs_lo = {**base_inputs, key: lo}
        inputs_hi = {**base_inputs, key: hi}
        npv_lo = run_single(inputs_lo)
        npv_hi = run_single(inputs_hi)
        low_impacts.append(npv_lo  - base_npv)
        high_impacts.append(npv_hi - base_npv)
        labels.append(input_labels[key])
    
    # Sort by total range (absolute)
    ranges = [abs(h - l) for h, l in zip(high_impacts, low_impacts)]
    order  = np.argsort(ranges)
    labels_sorted     = [labels[i]       for i in order]
    low_sorted        = [low_impacts[i]  for i in order]
    high_sorted       = [high_impacts[i] for i in order]
    
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(labels_sorted))
    
    for i, (lo, hi, lbl) in enumerate(zip(low_sorted, high_sorted, labels_sorted)):
        lo_color = '#c0392b' if lo < 0 else '#4caf50'
        hi_color = '#4caf50' if hi > 0 else '#c0392b'
        ax.barh(i, lo, left=0, color=lo_color, edgecolor='white', height=0.5)
        ax.barh(i, hi, left=0, color=hi_color, edgecolor='white', height=0.5)
        ax.text(-0.15, i, f"${lo:+.1f}B", va='center', ha='right', fontsize=9)
        ax.text(0.05,  i, f"${hi:+.1f}B", va='center', ha='left',  fontsize=9)
    
    ax.axvline(0, color='black', lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_sorted, fontsize=10)
    ax.set_xlabel("Change in 30-year NPV vs base case ($B)")
    ax.set_title(f"Sensitivity analysis — what drives NPV uncertainty most?\n"
                f"(Base case NPV: ${base_npv:+.1f}B)",
                fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}B"))
    
    legend_patches = [
        mpatches.Patch(color='#4caf50', label='Favourable direction'),
        mpatches.Patch(color='#c0392b', label='Unfavourable direction'),
    ]
    ax.legend(handles=legend_patches, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot20_sensitivity_tornado.png", dpi=150)
    plt.close()
    print("  Saved: plot20_sensitivity_tornado.png")

    # ── STEP 7: PLOT 21 — BREAKEVEN ANALYSIS ─────────────────────────────────────
    
    valid_be = breakeven_year[breakeven_year <= N_YEARS]
    pct_breakeven = len(valid_be) / N_SIMS
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # Left: breakeven year distribution
    if len(valid_be) > 0:
        ax1.hist(valid_be, bins=25, color=DIST_COLOR,
                edgecolor='white', linewidth=0.3, alpha=0.85)
        ax1.axvline(np.median(valid_be), color=MEDIAN_COLOR, lw=2,
                    label=f"Median: year {np.median(valid_be):.0f}")
        ax1.axvline(np.percentile(valid_be, 25), color='#888888', lw=1.2, ls='--',
                    label=f"25th pct: year {np.percentile(valid_be,25):.0f}")
        ax1.axvline(np.percentile(valid_be, 75), color='#888888', lw=1.2, ls='--',
                    label=f"75th pct: year {np.percentile(valid_be,75):.0f}")
        ax1.set_xlabel("Year when transit cost/trip < car cost/trip")
        ax1.set_ylabel("Frequency")
        ax1.set_title(f"Breakeven year distribution\n"
                    f"({pct_breakeven:.1%} of simulations break even within 30 yrs)",
                    fontsize=11)
        ax1.legend(fontsize=9)
    
    # Right: cumulative probability of breakeven by year
    be_years = np.arange(1, N_YEARS + 1)
    cum_pct  = [(breakeven_year <= yr).mean() for yr in be_years]
    ax2.plot(be_years, [c * 100 for c in cum_pct], color=DIST_COLOR, lw=2.5)
    ax2.axhline(50, color=MEDIAN_COLOR, lw=1.5, ls='--', label='50% probability')
    ax2.axhline(80, color='#888888',    lw=1.2, ls=':', label='80% probability')
    ax2.fill_between(be_years, [c * 100 for c in cum_pct], alpha=0.15, color=BAND_COLOR)
    ax2.set_xlabel("Year of operation")
    ax2.set_ylabel("Probability of breakeven by this year (%)")
    ax2.set_title("Cumulative breakeven probability\nby year of operation", fontsize=11)
    ax2.set_xlim(1, N_YEARS)
    ax2.set_ylim(0, 100)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
    ax2.legend(fontsize=9)
    
    fig.suptitle("Breakeven analysis — when does transit cost/trip beat car cost/trip?",
                fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot21_breakeven.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plot21_breakeven.png")

    # ── STEP 8: PLOT 22 — TRANSIT VS HIGHWAY INVESTMENT ──────────────────────────
    # Compare: $12.9B in transit vs $12.9B in equivalent highway expansion
    # Highway NPV based on FHWA value of time savings methodology
    # Typical highway expansion: $5-10M per lane-mile, modest congestion relief
    
    print("  Building transit vs highway comparison...")
    
    # Highway scenario: $12.9B buys ~645 lane-miles of new freeway
    # ($20M/lane-mile for Michigan at-grade expansion — conservative)
    hwy_lane_miles   = BASE_CAPEX_M / 20.0
    # Value of time savings: 30,000 vehicles/day × $0.50 saved per trip
    # (modest congestion relief — induced demand erodes most savings within 10 yrs)
    hwy_daily_savings = 30_000 * 0.50
    
    hwy_npv_sims = np.zeros(N_SIMS)
    for i in range(N_SIMS):
        r       = discount_rate[i]
        # Highway congestion relief degrades over time as induced demand fills capacity
        # Research shows 50-100% of new capacity filled within 5-10 years
        decay   = rng.uniform(0.05, 0.12)   # annual benefit decay rate
        pv_cost = -BASE_CAPEX_M * 1e6
        pv_ben  = 0
        for yr in range(1, N_YEARS + 1):
            # Annual benefit decays as induced demand fills new lanes
            annual_ben = hwy_daily_savings * 300 * (1 - decay) ** yr
            pv_ben += annual_ben / ((1 + r) ** yr)
        hwy_npv_sims[i] = pv_cost + pv_ben
    
    hwy_npv_B = hwy_npv_sims / 1e9
    
    fig, ax = plt.subplots(figsize=(11, 6))
    
    bins = np.linspace(min(npv_B.min(), hwy_npv_B.min()) - 2,
                    max(npv_B.max(), hwy_npv_B.max()) + 2, 70)
    
    ax.hist(npv_B,     bins=bins, alpha=0.7, color=DIST_COLOR,
            edgecolor='white', linewidth=0.3, label='Transit investment NPV')
    ax.hist(hwy_npv_B, bins=bins, alpha=0.7, color=HIGHWAY_COLOR,
            edgecolor='white', linewidth=0.3, label='Equivalent highway investment NPV')
    
    ax.axvline(np.median(npv_B),     color=DIST_COLOR,    lw=2.5, ls='--',
            label=f"Transit median: ${np.median(npv_B):+.1f}B")
    ax.axvline(np.median(hwy_npv_B), color=HIGHWAY_COLOR, lw=2.5, ls='--',
            label=f"Highway median: ${np.median(hwy_npv_B):+.1f}B")
    ax.axvline(0, color='black', lw=1, ls=':')
    
    ax.set_xlabel("30-year NPV ($B, 2024$)", fontsize=11)
    ax.set_ylabel("Frequency (simulations)", fontsize=11)
    ax.set_title(f"Transit vs highway: NPV comparison for $12.9B investment\n"
                f"Highway benefits eroded by induced demand; transit benefits grow with ridership",
                fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}B"))
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot22_transit_vs_highway.png", dpi=150)
    plt.close()
    print("  Saved: plot22_transit_vs_highway.png")

    # ── BONUS: PLOT 23 — BREAKEVEN RIDERSHIP ─────────────────────────────────────
    # At what annual ridership does the system NPV turn positive?
    # Hold all other inputs at base case, vary ridership scalar
    
    print("\nBuilding breakeven ridership chart...")
    
    ridership_scalars = np.linspace(0.5, 8.0, 200)   # 0.5x to 8x base ridership
    npv_at_scale      = []
    
    for scalar in ridership_scalars:
        pv = -BASE_CAPEX_M * 1.35 * 1e6   # base case overrun
        riders = BASE_ANNUAL_RIDERS * scalar * 0.75   # year-1 realisation
        for yr in range(1, N_YEARS + 1):
            if yr > 1:
                riders = riders * (1 + 0.025)
            riders = min(riders, 1_500_000 * 0.50 * 300)   # higher ceiling for this analysis
            annual_opex_M = BASE_ANNUAL_OPEX_M * ((1.03) ** yr)
            avg_fare = 2.50 * ((1.02) ** yr)
            fare_rev_M = (riders * avg_fare) / 1e6
            net_opex_M = max(annual_opex_M - fare_rev_M, annual_opex_M * 0.85)
            maint_M = BASE_CAPEX_M * 1.35 * 0.015
            gross_benefit_M = (riders * (CAR_COST_PER_TRIP + CARBON_BENEFIT_PER_TRIP)) / 1e6
            net_benefit_M = gross_benefit_M - net_opex_M - maint_M
            pv += (net_benefit_M * 1e6) / ((1.05) ** yr)
        npv_at_scale.append(pv / 1e9)
    
    npv_at_scale = np.array(npv_at_scale)
    annual_riders_at_scale = ridership_scalars * BASE_ANNUAL_RIDERS
    
    # Find breakeven scalar
    be_idx = np.argmin(np.abs(npv_at_scale))
    be_scalar   = ridership_scalars[be_idx]
    be_riders_M = annual_riders_at_scale[be_idx] / 1e6
    
    # Reference points
    current_scalar   = 1.0
    nyc_scalar       = 2.902e9 / BASE_ANNUAL_RIDERS   # NYC MTA annual riders
    chicago_scalar   = 2.007e8 / BASE_ANNUAL_RIDERS
    
    fig, ax = plt.subplots(figsize=(11, 6))
    
    # Shade positive/negative regions
    ax.fill_between(annual_riders_at_scale / 1e6, npv_at_scale,
                    where=npv_at_scale >= 0, alpha=0.15, color='#4caf50',
                    label='NPV positive region')
    ax.fill_between(annual_riders_at_scale / 1e6, npv_at_scale,
                    where=npv_at_scale < 0, alpha=0.15, color='#c0392b',
                    label='NPV negative region')
    
    ax.plot(annual_riders_at_scale / 1e6, npv_at_scale,
            color=DIST_COLOR, lw=2.5, zorder=5)
    ax.axhline(0, color='black', lw=1, ls=':')
    
    # Breakeven marker
    ax.axvline(annual_riders_at_scale[be_idx] / 1e6, color=MEDIAN_COLOR,
            lw=2, ls='--', label=f'Breakeven: {be_riders_M:.1f}M riders/yr')
    
    # Reference points
    for label, scalar, color in [
        ("Current\nMichigan", 1.0, '#888888'),
        ("Chicago\nCTA scale", chicago_scalar, HIGHWAY_COLOR),
    ]:
        riders_m = scalar * BASE_ANNUAL_RIDERS / 1e6
        npv_val  = np.interp(riders_m, annual_riders_at_scale/1e6, npv_at_scale)
        ax.scatter(riders_m, npv_val, s=80, color=color, zorder=6, edgecolors='white')
        ax.annotate(label, xy=(riders_m, npv_val),
                    xytext=(riders_m + 0.1, npv_val - 3),
                    fontsize=8.5, color=color,
                    arrowprops=dict(arrowstyle='->', color=color, lw=1))
    
    ax.set_xlabel("Annual system ridership (millions)", fontsize=11)
    ax.set_ylabel("30-year NPV ($B)", fontsize=11)
    ax.set_title("Breakeven ridership analysis\n"
                "How many annual riders does the Michigan system need to achieve positive NPV?",
                fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.1f}M"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}B"))
    ax.legend(fontsize=9)
    
    # Annotation box
    ax.text(0.97, 0.05,
            f"Breakeven requires\n~{be_riders_M:.1f}M riders/yr\n"
            f"({be_scalar:.1f}× current Michigan\nmodel ridership)",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                    edgecolor='#cccccc', alpha=0.9))
    
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot23_breakeven_ridership.png", dpi=150)
    plt.close()
    print("  Saved: plot23_breakeven_ridership.png")
    print(f"\n  Breakeven ridership: {be_riders_M:.2f}M annual riders "
        f"({be_scalar:.1f}× current model)")
    print(f"  Chicago CTA 2024:    {chicago_scalar:.1f}× current model")

    # ── STEP 9: EXPORT RESULTS ───────────────────────────────────────────────────
    
    print("\nExporting results...")
    
    results_summary = pd.DataFrame({
        "metric": [
            "Base case NPV ($B)",
            "Median NPV ($B)",
            "Mean NPV ($B)",
            "5th percentile NPV ($B)",
            "95th percentile NPV ($B)",
            "P(NPV > 0)",
            "Median breakeven year",
            "P(breakeven within 30yr)",
            "Median transit NPV ($B)",
            "Median highway NPV ($B)",
            "Total capital ($B)",
            "Year-1 annual riders",
            "Base discount rate",
            "N simulations",
        ],
        "value": [
            round(base_npv, 2),
            round(np.median(npv_B), 2),
            round(np.mean(npv_B), 2),
            round(np.percentile(npv_B, 5), 2),
            round(np.percentile(npv_B, 95), 2),
            round((npv_B > 0).mean(), 3),
            round(np.median(valid_be), 1) if len(valid_be) > 0 else "None",
            round(pct_breakeven, 3),
            round(np.median(npv_B), 2),
            round(np.median(hwy_npv_B), 2),
            round(BASE_CAPEX_M / 1000, 2),
            int(BASE_ANNUAL_RIDERS),
            BASE_DISCOUNT_RATE,
            N_SIMS,
        ]
    })
    results_summary.to_csv(f"{CLEANED_DIR}monte_carlo_results.csv", index=False)
    
    # Also save full simulation arrays for further analysis
    sim_df = pd.DataFrame({
        "npv_transit_B":    npv_B,
        "npv_highway_B":    hwy_npv_B,
        "breakeven_year":   breakeven_year,
        "capex_overrun":    capex_overrun,
        "ridership_y1":     ridership_y1,
        "ridership_growth": ridership_growth,
        "opex_inflation":   opex_inflation,
        "discount_rate":    discount_rate,
        "fare_recovery":    fare_recovery,
    })
    sim_df.to_csv(f"{CLEANED_DIR}monte_carlo_simulations.csv", index=False)
    
    print("  monte_carlo_results.csv")
    print("  monte_carlo_simulations.csv")
    
    print("\n" + "="*60)
    print("MONTE CARLO SUMMARY")
    print("="*60)
    print(f"  Base case NPV:          ${base_npv:+.1f}B")
    print(f"  Median NPV:             ${np.median(npv_B):+.1f}B")
    print(f"  90% confidence interval: ${np.percentile(npv_B,5):+.1f}B to "
        f"${np.percentile(npv_B,95):+.1f}B")
    print(f"  Probability positive:    {(npv_B > 0).mean():.1%}")
    print(f"  Median breakeven year:   {np.median(valid_be):.0f}" if len(valid_be) > 0
        else "  No breakeven within 30yr (median)")
    print(f"  Transit vs highway:      ${np.median(npv_B)-np.median(hwy_npv_B):+.1f}B advantage")
    print(f"\n  Top sensitivity drivers:")
    sorted_sens = sorted(zip(labels, [abs(h-l) for h,l in zip(high_impacts,low_impacts)]),
                        key=lambda x: x[1], reverse=True)
    for lbl, rng_val in sorted_sens:
        print(f"    {lbl:<35} ±${rng_val/2:.1f}B NPV range")
    
    print("\nDone. Pipeline complete.")
    print("\nFile pipeline summary:")
    print("  ntd_analysis.py          → ntd_system_clean.csv, ntd_mode_clean.csv")
    print("  ntd_benchmark.py         → benchmark_clean.csv")
    print("  ntd_synthetic_control.py → synthetic_control_results.csv")
    print("  ntd_tier_model.py        → tier_model_results.csv")
    print("  ntd_monte_carlo.py       → monte_carlo_results.csv, monte_carlo_simulations.csv")

if __name__ == "__main__":
    main()
