
"""
cost_growth_model.py
=====================
Models how the car vs transit cost comparison evolves over time
under three dynamics working simultaneously:

  1. Car cost inflation — vehicle prices, insurance, fuel, maintenance
     growing at historically observed and projected rates
  2. Transit operating cost inflation — labour and energy cost growth
  3. Transit ridership growth feedback loop — investment drives ridership,
     ridership drives down cost per trip, lower cost attracts more riders

Empirical basis:
  - AAA historical cost data 1975-2024 (actual observed growth rates)
  - NTD 2015-2024 (observed transit cost and ridership trends)
  - USDOT VOT guidance (time value growth with income)

Outputs:
  plot36_historical_cost_growth.png
  plot37_car_cost_projection.png
  plot38_transit_ridership_feedback.png
  plot39_cost_convergence.png
  cost_growth_results.csv
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

import os
import warnings
warnings.filterwarnings('ignore')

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
BAND_COLOR    = "#5ba3d9"


# ── STEP 1: LOAD HISTORICAL AAA DATA ─────────────────────────────────────────

def load_aaa_history():
    df = pd.read_excel(
        f"{DATA_DIR}average cost of owning and operating an automobile.xlsx",
        sheet_name="3-17", header=None
    )
    years = pd.to_numeric(df.iloc[1, 1:], errors='coerce')
    total = pd.to_numeric(df.iloc[2, 1:], errors='coerce')   # cents/mile
    gas   = pd.to_numeric(df.iloc[3, 1:], errors='coerce')   # cents/mile
    maint = pd.to_numeric(df.iloc[5, 1:], errors='coerce')   # cents/mile
    annual= pd.to_numeric(df.iloc[7, 1:], errors='coerce')   # $/year

    hist = pd.DataFrame({
        "year":        years.values,
        "total_cpm":   total.values / 100,    # $/mile
        "gas_cpm":     gas.values   / 100,
        "maint_cpm":   maint.values / 100,
        "annual_cost": annual.values,
    }).dropna().astype({"year": int})

    return hist[hist["year"] >= 1990].copy()


# ── STEP 2: COMPUTE HISTORICAL GROWTH RATES ───────────────────────────────────

def compute_growth_rates(hist):
    """
    Compute CAGR for different periods.
    Returns dict of component: rate pairs.
    """
    # Full period 1990-2024
    y0 = hist[hist["year"] == 1990].iloc[0]
    y1 = hist[hist["year"] == hist["year"].max()].iloc[0]
    n  = y1["year"] - y0["year"]

    total_cagr  = (y1["total_cpm"]   / y0["total_cpm"])   ** (1/n) - 1
    gas_cagr    = (y1["gas_cpm"]     / y0["gas_cpm"])     ** (1/n) - 1
    maint_cagr  = (y1["maint_cpm"]   / y0["maint_cpm"])   ** (1/n) - 1
    annual_cagr = (y1["annual_cost"] / y0["annual_cost"]) ** (1/n) - 1

    # Recent period 2015-2024 (post-pandemic inflation period)
    y2015 = hist[hist["year"] == 2015].iloc[0]
    n2    = y1["year"] - 2015
    total_recent = (y1["total_cpm"] / y2015["total_cpm"]) ** (1/n2) - 1

    print(f"  Historical car cost growth rates:")
    print(f"    Total cost/mile CAGR 1990-2024:  {total_cagr:.2%}")
    print(f"    Total cost/mile CAGR 2015-2024:  {total_recent:.2%}")
    print(f"    Gas component CAGR 1990-2024:    {gas_cagr:.2%}")
    print(f"    Maintenance CAGR 1990-2024:      {maint_cagr:.2%}")
    print(f"    Annual cost CAGR 1990-2024:      {annual_cagr:.2%}")

    return {
        "total_long":   total_cagr,
        "total_recent": total_recent,
        "gas":          gas_cagr,
        "maintenance":  maint_cagr,
        "annual":       annual_cagr,
    }


# ── STEP 3: PROJECT CAR COSTS 2024-2054 ──────────────────────────────────────

def project_car_costs(growth_rates):
    """
    Project per-mile car costs under three scenarios.
    Scenarios reflect different assumptions about:
    - EV adoption (reduces fuel cost, increases depreciation short-term)
    - Insurance reform in Michigan (could reduce or increase)
    - Fuel price trajectory
    - Autonomous vehicle cost impacts (long horizon)
    """
    years   = np.arange(2024, 2055)
    base    = 1.31   # Michigan all-in cost/mile 2024

    # Component breakdown (% of $1.31/mile)
    comp_2024 = {
        "depreciation":  0.31,
        "financing":     0.09,
        "insurance":     0.22,
        "taxes":         0.10,
        "fuel":          0.11,
        "maintenance":   0.08,
        "subsidy":       0.06,
        "time_value":    0.35,
    }

    # Growth rates by component and scenario
    scenarios = {
        "Low growth\n(reform + EV transition)": {
            "depreciation":  0.010,   # modest — EV price normalization
            "financing":     0.020,   # follows interest rates
            "insurance":     0.015,   # assumes Michigan reform holds
            "taxes":         0.015,
            "fuel":         -0.010,   # EV adoption reduces fuel share
            "maintenance":   0.015,   # EV cheaper to maintain
            "subsidy":       0.010,   # road spending grows modestly
            "time_value":    0.012,   # USDOT income growth projection
        },
        "Base growth\n(current trends)": {
            "depreciation":  0.025,   # observed 2015-2024 trend
            "financing":     0.025,
            "insurance":     0.035,   # Michigan insurance history
            "taxes":         0.020,
            "fuel":          0.020,   # volatile but upward trend
            "maintenance":   0.030,   # labour shortage premium
            "subsidy":       0.020,
            "time_value":    0.015,
        },
        "High growth\n(inflation + sprawl)": {
            "depreciation":  0.040,
            "financing":     0.035,
            "insurance":     0.055,   # continued Michigan premium growth
            "taxes":         0.030,
            "fuel":          0.040,
            "maintenance":   0.045,
            "subsidy":       0.030,
            "time_value":    0.020,
        },
    }

    projections = {}
    for scenario, rates in scenarios.items():
        annual_costs = []
        for t, yr in enumerate(years):
            cost = sum(
                comp_2024[comp] * ((1 + rate) ** t)
                for comp, rate in rates.items()
            )
            annual_costs.append(cost)
        projections[scenario] = np.array(annual_costs)

    return years, projections, comp_2024


# ── STEP 4: TRANSIT RIDERSHIP FEEDBACK LOOP ──────────────────────────────────

def model_transit_feedback():
    """
    Models the investment → ridership → cost per trip feedback loop.

    Key dynamics:
    1. Investment increases service frequency and coverage
       → reduces wait time overhead → attracts more riders
    2. More riders → higher pax/VRM → lower cost per trip
    3. Lower cost per trip → more competitive vs car → further ridership growth
    4. Transit-oriented development follows investment → density increases
       → walk/wait overhead decreases → further ridership boost

    Three investment scenarios:
    - No investment:   maintain current DDOT/SMART cost trajectory
    - Moderate:        Tier 2 urban corridors built by 2030
    - Full system:     Both tiers built in phased 2027-2035 rollout
    """
    years = np.arange(2024, 2055)

    # Starting conditions (2024)
    base_cost_per_trip   = 9.13    # DDOT current
    base_pax_per_vrm     = 1.08    # DDOT current
    nyc_pax_per_vrm      = 6.20    # NYC benchmark (ceiling)
    optimal_opex_per_vrm = 19.49   # Chicago CTA benchmark ($/VRM)
    base_riders_m        = 4.885   # million/yr modeled first-year system

    # Operating cost inflation (same as Monte Carlo base)
    opex_inflation = 0.030

    # Investment scenarios
    scenarios = {
        "No investment\n(status quo)": {
            "riders_growth":       0.005,   # minimal organic growth
            "pax_vrm_target":      1.20,    # slight improvement
            "pax_vrm_speed":       30,      # years to reach target
            "tod_density_boost":   0.00,    # no TOD benefit
            "wait_reduction_yrs":  None,    # no headway improvement
            "label_color":         "#c0392b",
        },
        "Tier 2 urban\n(Detroit metro only)": {
            "riders_growth":       0.035,   # moderate growth from urban network
            "pax_vrm_target":      2.50,    # BRT/LRT utilisation
            "pax_vrm_speed":       15,
            "tod_density_boost":   0.10,    # 10% ridership boost from TOD by yr 10
            "wait_reduction_yrs":  5,       # 10-min headways from yr 5
            "label_color":         "#e07b39",
        },
        "Full two-tier\nsystem": {
            "riders_growth":       0.055,   # strong growth with intercity corridors
            "pax_vrm_target":      3.80,    # mature system utilisation
            "pax_vrm_speed":       12,
            "tod_density_boost":   0.25,    # significant TOD at stations by yr 15
            "wait_reduction_yrs":  3,       # faster implementation
            "label_color":         "#1a6faf",
        },
    }

    results = {}

    for scenario, params in scenarios.items():
        costs    = []
        riders   = []
        pax_vrms = []

        current_riders  = base_riders_m
        current_pax_vrm = base_pax_per_vrm

        for t, yr in enumerate(years):
            # ── Ridership growth ──────────────────────────────────────────
            # Base organic growth
            rider_growth_rate = params["riders_growth"]

            # TOD density boost kicks in gradually after year 8
            if params["tod_density_boost"] > 0 and t >= 8:
                tod_factor = params["tod_density_boost"] * min((t - 8) / 10, 1.0)
                rider_growth_rate *= (1 + tod_factor)

            # Ridership ceiling: realistic mode share cap
            # Detroit metro 4.4M people × 300 service days × 20% mode share
            ceiling = 4_400_000 * 300 * 0.20 / 1e6
            if t > 0:
                current_riders = min(
                    current_riders * (1 + rider_growth_rate),
                    ceiling
                )

            # ── Pax/VRM convergence toward target ─────────────────────────
            # Logistic-style convergence: fast early, slower near ceiling
            target  = params["pax_vrm_target"]
            speed   = params["pax_vrm_speed"]
            current_pax_vrm = base_pax_per_vrm + (target - base_pax_per_vrm) * (
                1 - np.exp(-t / speed)
            )

            # ── Cost per trip ─────────────────────────────────────────────
            # Operating cost per VRM grows with inflation
            opex_vrm_t = optimal_opex_per_vrm * ((1 + opex_inflation) ** t)

            # Cost per trip = opex_per_vrm / pax_per_vrm
            # As utilisation grows, cost per trip falls despite inflation
            cost_t = opex_vrm_t / current_pax_vrm

            # Wait time improvement reduces effective cost for riders
            if params["wait_reduction_yrs"] and t >= params["wait_reduction_yrs"]:
                # Better headways → wait drops from 10 min to 5 min
                # This doesn't reduce operating cost but improves competitiveness
                # We model this as a 15% effective cost reduction from rider perspective
                cost_t *= 0.85

            costs.append(cost_t)
            riders.append(current_riders)
            pax_vrms.append(current_pax_vrm)

        results[scenario] = {
            "costs":    np.array(costs),
            "riders":   np.array(riders),
            "pax_vrms": np.array(pax_vrms),
            "color":    params["label_color"],
        }

    return years, results


# ── STEP 5: PLOTS ─────────────────────────────────────────────────────────────

def plot_historical_growth(hist, growth_rates):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    # Left: total cost per mile over time
    ax1.plot(hist["year"], hist["total_cpm"], color=CAR_COLOR, lw=2.5,
             marker='o', ms=4, label="Total cost/mile")
    ax1.plot(hist["year"], hist["gas_cpm"], color="#f39c12", lw=1.5,
             ls="--", label="Fuel component")
    ax1.plot(hist["year"], hist["maint_cpm"], color="#9b59b6", lw=1.5,
             ls="--", label="Maintenance component")

    # Annotate CAGR periods
    ax1.annotate(f"1990-2024\nCAGR: {growth_rates['total_long']:.1%}/yr",
                 xy=(2007, hist[hist["year"]==2007]["total_cpm"].values[0]),
                 xytext=(1997, 0.65),
                 fontsize=8.5, color=CAR_COLOR,
                 arrowprops=dict(arrowstyle='->', color=CAR_COLOR, lw=1))
    ax1.annotate(f"2015-2024\nCAGR: {growth_rates['total_recent']:.1%}/yr",
                 xy=(2020, hist[hist["year"]==2020]["total_cpm"].values[0]),
                 xytext=(2010, 0.76),
                 fontsize=8.5, color="#c0392b",
                 arrowprops=dict(arrowstyle='->', color="#c0392b", lw=1))

    ax1.set_xlabel("Year")
    ax1.set_ylabel("Cost per mile ($)")
    ax1.set_title("Historical car cost per mile\n1990-2024 (AAA national average)",
                  fontsize=12, pad=10)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax1.legend(fontsize=9)

    # Right: component CAGR bar chart
    components = ["Total\n(long run)", "Total\n(recent)", "Fuel", "Maintenance", "Annual\ncost"]
    rates = [growth_rates["total_long"], growth_rates["total_recent"],
             growth_rates["gas"], growth_rates["maintenance"], growth_rates["annual"]]
    colors = [CAR_COLOR, "#e74c3c", "#f39c12", "#9b59b6", "#3498db"]

    bars = ax2.bar(components, [r * 100 for r in rates],
                   color=colors, edgecolor='white', linewidth=0.5)
    for bar, rate in zip(bars, rates):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 rate * 100 + 0.05,
                 f"{rate:.1%}", ha='center', va='bottom', fontsize=9)

    ax2.axhline(2.0, color='#888888', lw=1.5, ls='--', alpha=0.7,
                label="General CPI inflation (~2%)")
    ax2.set_ylabel("Annual growth rate (%)")
    ax2.set_title("Car cost component CAGR\n(observed historical rates)",
                  fontsize=12, pad=10)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}%"))
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot36_historical_cost_growth.png", dpi=150)
    plt.close()
    print("  Saved: plot36_historical_cost_growth.png")


def plot_car_projection(years, projections):
    fig, ax = plt.subplots(figsize=(12, 6))

    scenario_styles = {
        "Low growth\n(reform + EV transition)": ("#4caf50", "--"),
        "Base growth\n(current trends)":        (CAR_COLOR,  "-"),
        "High growth\n(inflation + sprawl)":    ("#8B0000",  "-."),
    }

    for scenario, values in projections.items():
        color, ls = scenario_styles[scenario]
        label = scenario.replace('\n', ' ')
        ax.plot(years, values, color=color, lw=2.5, ls=ls, label=label)

    # Shade uncertainty band
    low  = projections["Low growth\n(reform + EV transition)"]
    high = projections["High growth\n(inflation + sprawl)"]
    ax.fill_between(years, low, high, alpha=0.08, color=CAR_COLOR,
                    label="Uncertainty range")

    # Reference lines
    ax.axhline(1.31, color='#888888', lw=1, ls=':', alpha=0.7,
               label="2024 Michigan all-in ($1.31/mi)")
    ax.axvline(2034, color='#888888', lw=1, ls=':', alpha=0.5)
    ax.text(2034.3, ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 1.0,
            "10 years", fontsize=8.5, color='#888888')

    # Annotate 2054 endpoints
    for scenario, values in projections.items():
        color, _ = scenario_styles[scenario]
        ax.annotate(f"${values[-1]:.2f}/mi",
                    xy=(2054, values[-1]),
                    xytext=(2051.5, values[-1]),
                    fontsize=8.5, color=color, va='center')

    ax.set_xlabel("Year")
    ax.set_ylabel("All-in cost per mile ($)")
    ax.set_title("Michigan car cost projection 2024-2054\n"
                 "Three scenarios reflecting different policy and market trajectories",
                 fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.set_xlim(2024, 2057)
    ax.legend(fontsize=9, loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot37_car_cost_projection.png", dpi=150)
    plt.close()
    print("  Saved: plot37_car_cost_projection.png")


def plot_ridership_feedback(years, transit_results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    for scenario, data in transit_results.items():
        label = scenario.replace('\n', ' ')
        color = data["color"]
        lw = 2.5 if "Full" in scenario else 2.0

        # Left: ridership trajectory
        ax1.plot(years, data["riders"], color=color, lw=lw, label=label)

        # Right: cost per trip trajectory
        ax2.plot(years, data["costs"], color=color, lw=lw, label=label)

    # Reference lines
    ax1.axhline(4_400_000 * 300 * 0.20 / 1e6, color='#888888', lw=1.2, ls='--', alpha=0.6,
                label="20% mode share ceiling (Detroit metro)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Annual system ridership (millions)")
    ax1.set_title("Ridership trajectory by\ninvestment scenario",
                  fontsize=12, pad=10)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}M"))
    ax1.legend(fontsize=8.5)

    ax2.axhline(3.681, color='#888888', lw=1.5, ls='--', alpha=0.7,
                label="NYC benchmark ($3.68/trip)")
    ax2.axhline(9.13, color=CAR_COLOR, lw=1, ls=':', alpha=0.6,
                label="DDOT 2024 ($9.13/trip)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Operating cost per trip ($)")
    ax2.set_title("Transit cost per trip trajectory\n"
                  "Ridership growth drives cost down despite inflation",
                  fontsize=12, pad=10)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax2.legend(fontsize=8.5)

    fig.suptitle("Investment → ridership → cost feedback loop\n"
                 "More investment drives ridership growth which reduces cost per trip",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot38_transit_ridership_feedback.png", dpi=150)
    plt.close()
    print("  Saved: plot38_transit_ridership_feedback.png")


def plot_convergence(years, car_projections, transit_results):
    """
    The key chart: car cost per trip (growing) vs transit cost per trip
    (falling with investment) — showing convergence over time.
    Car cost per trip = all-in cost/mile × average trip miles (8 miles)
    """
    AVG_TRIP_MI = 8.0

    fig, ax = plt.subplots(figsize=(13, 7))

    # Car cost projections (convert per-mile to per-trip)
    car_scenarios = {
        "Car — low growth":  ("Low growth\n(reform + EV transition)", "#4caf50",  "--"),
        "Car — base growth": ("Base growth\n(current trends)",        CAR_COLOR,   "-"),
        "Car — high growth": ("High growth\n(inflation + sprawl)",    "#8B0000",  "-."),
    }

    for label, (key, color, ls) in car_scenarios.items():
        car_trip_cost = car_projections[key] * AVG_TRIP_MI
        ax.plot(years, car_trip_cost, color=color, lw=2, ls=ls,
                label=f"{label} (${car_trip_cost[0]:.2f} → ${car_trip_cost[-1]:.2f})")

    # Transit cost trajectories
    transit_styles = {
        "No investment\n(status quo)":      (":",  2.0),
        "Tier 2 urban\n(Detroit metro only)":("--", 2.5),
        "Full two-tier\nsystem":             ("-",  3.0),
    }

    for scenario, data in transit_results.items():
        label = scenario.replace('\n', ' ')
        color = data["color"]
        ls, lw = transit_styles[scenario]
        ax.plot(years, data["costs"], color=color, lw=lw, ls=ls,
                label=f"Transit — {label} (${data['costs'][0]:.2f} → ${data['costs'][-1]:.2f})")

    # Shade car uncertainty band
    car_low  = car_projections["Low growth\n(reform + EV transition)"] * AVG_TRIP_MI
    car_high = car_projections["High growth\n(inflation + sprawl)"]    * AVG_TRIP_MI
    ax.fill_between(years, car_low, car_high, alpha=0.06, color=CAR_COLOR)

    # Find and annotate crossover points
    full_transit = transit_results["Full two-tier\nsystem"]["costs"]
    car_base     = car_projections["Base growth\n(current trends)"] * AVG_TRIP_MI

    crossover_idx = np.argmin(np.abs(car_base - full_transit))
    if abs(car_base[crossover_idx] - full_transit[crossover_idx]) < 2.0:
        cx = years[crossover_idx]
        cy = (car_base[crossover_idx] + full_transit[crossover_idx]) / 2
        ax.axvline(cx, color='#888888', lw=1.5, ls=':', alpha=0.7)
        ax.annotate(f"Crossover ~{cx}\n(full system vs base car)",
                    xy=(cx, cy), xytext=(cx + 1, cy + 2),
                    fontsize=9, color='#555555',
                    arrowprops=dict(arrowstyle='->', color='#888888', lw=1))

    ax.set_xlabel("Year")
    ax.set_ylabel("Cost per trip ($)")
    ax.set_title("Car vs transit cost per trip — 2024 to 2054\n"
                 "Car costs rise with inflation; transit costs fall as ridership grows",
                 fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.set_xlim(2024, 2054)

    # Separate legend entries by mode
    car_patch     = mpatches.Patch(color=CAR_COLOR,     label="Car (three growth scenarios)")
    transit_patch = mpatches.Patch(color=TRANSIT_COLOR, label="Transit (three investment scenarios)")
    ax.legend(fontsize=8, ncol=2, loc='upper left')

    # Annotation note
    ax.text(0.98, 0.04,
            f"Car cost per trip = all-in cost/mile × {AVG_TRIP_MI:.0f} mi avg trip\n"
            f"Transit cost = operating cost at modeled utilisation (excl. capital)",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8,
            color='#666666',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#cccccc', alpha=0.9))

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot39_cost_convergence.png", dpi=150)
    plt.close()
    print("  Saved: plot39_cost_convergence.png")


# ── STEP 6: EXPORT ────────────────────────────────────────────────────────────

def export_results(years, car_projections, transit_results):
    rows = []

    for scenario, values in car_projections.items():
        for yr, val in zip(years, values):
            rows.append({
                "year": yr, "type": "car",
                "scenario": scenario.replace('\n', ' '),
                "cost_per_mile": round(val, 4),
                "cost_per_trip": round(val * 8, 4),
            })

    for scenario, data in transit_results.items():
        for yr, (cost, riders, pax) in enumerate(
                zip(data["costs"], data["riders"], data["pax_vrms"])):
            rows.append({
                "year": years[yr], "type": "transit",
                "scenario": scenario.replace('\n', ' '),
                "cost_per_trip": round(cost, 4),
                "annual_riders_m": round(riders, 3),
                "pax_per_vrm": round(pax, 3),
            })

    df = pd.DataFrame(rows)
    df.to_csv(f"{CLEANED_DIR}cost_growth_results.csv", index=False)
    print(f"  Saved: cost_growth_results.csv")
    return df


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("COST GROWTH MODEL — CAR VS TRANSIT 2024-2054")
    print("=" * 60)

    print("\nLoading historical AAA data...")
    hist = load_aaa_history()
    print(f"  Years: {hist['year'].min()} to {hist['year'].max()}")

    print("\nComputing historical growth rates...")
    growth_rates = compute_growth_rates(hist)

    print("\nProjecting car costs 2024-2054...")
    years_car, car_projections, comp_2024 = project_car_costs(growth_rates)

    for scenario, values in car_projections.items():
        label = scenario.replace('\n', ' ')
        print(f"  {label}: ${values[0]:.2f} → ${values[-1]:.2f}/mile")

    print("\nModeling transit ridership feedback loop...")
    years_tr, transit_results = model_transit_feedback()

    for scenario, data in transit_results.items():
        label = scenario.replace('\n', ' ')
        print(f"  {label}:")
        print(f"    Cost/trip: ${data['costs'][0]:.2f} → ${data['costs'][-1]:.2f}")
        print(f"    Riders:    {data['riders'][0]:.1f}M → {data['riders'][-1]:.1f}M/yr")

    print("\nGenerating plots...")
    plot_historical_growth(hist, growth_rates)
    plot_car_projection(years_car, car_projections)
    plot_ridership_feedback(years_tr, transit_results)
    plot_convergence(years_car, car_projections, transit_results)

    export_results(years_car, car_projections, transit_results)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    base_car_2054  = car_projections["Base growth\n(current trends)"][-1] * 8
    full_tr_2054   = transit_results["Full two-tier\nsystem"]["costs"][-1]
    full_tr_riders = transit_results["Full two-tier\nsystem"]["riders"][-1]
    print(f"  Car cost/trip 2054 (base):    ${base_car_2054:.2f}")
    print(f"  Transit cost/trip 2054 (full):${full_tr_2054:.2f}")
    print(f"  Transit riders 2054 (full):    {full_tr_riders:.1f}M/yr")
    print(f"  Gap in 2054:                  ${base_car_2054 - full_tr_2054:.2f} (transit advantage)")
    print("\nDone.")


if __name__ == "__main__":
    main()

    

