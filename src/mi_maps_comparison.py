
"""
michigan_maps_comparison.py
============================
Three outputs:
  1. Apples-to-apples cost comparison — car vs transit across commute distances
     Both modes use matching USDOT VOT methodology on all three cost layers
  2. Detroit corridor map — DDOT existing network + proposed upgrades
  3. Michigan statewide map — Tier 1 intercity corridors by demand
 
Outputs:
  plot29_cost_comparison_range.png
  plot30_detroit_corridor_map.png
  plot31_michigan_statewide_map.png
"""
 
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

import geopandas as gpd

from shapely.geometry import LineString, Point, Polygon, MultiPolygon
from shapely.ops import unary_union

import os
import warnings
warnings.filterwarnings('ignore')

def main():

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
    WALK_COLOR    = "#e07b39"
    EXIST_COLOR   = "#888888"
    UPGRADE_COLOR = "#e07b39"
    TIER1_COLOR   = "#1a6faf"

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 1 — APPLES-TO-APPLES COST COMPARISON ACROSS COMMUTE DISTANCES
    # ═══════════════════════════════════════════════════════════════════════════
    
    print("Building apples-to-apples comparison...")

    # ── Constants (Michigan-specific) ────────────────────────────────────────────
    
    MI_MEDIAN_HH_INCOME = 72_389
    MI_HOURLY            = MI_MEDIAN_HH_INCOME / 2080   # $34.80/hr
    
    # USDOT VOT percentages
    VOT_DRIVING       = 0.50   # personal local driving: 50% of wage
    VOT_TRANSIT_RIDE  = 0.50   # seated in-vehicle transit: 50% of wage
    VOT_WALK_WAIT     = 1.00   # walking + waiting: 100% of wage
    PRODUCTIVITY_DISC = 0.40   # 40% of transit ride time is productive (work/read)
    
    # Car cost parameters (Michigan-specific, from car_cost_model.py)
    CAR_FIXED_YR      = 6_732   # depreciation + financing (non-mileage)
    CAR_INSURANCE_YR  = 3_236   # Michigan insurance
    CAR_TAXES_YR      = 1_524   # Michigan registration/taxes
    CAR_VARIABLE_PMI  = 0.1066 + 0.0811  # fuel + maintenance per mile (Michigan)
    
    # Highway subsidy per mile (from HF10/SF1 analysis)
    HIGHWAY_SUBSIDY_PMI = 0.0562
    
    # Car speed (mph) — varies by trip type
    CAR_SPEED_SHORT = 20   # urban, stop-and-go
    CAR_SPEED_LONG  = 40   # suburban/freeway mix
    
    # Transit parameters — optimal utilisation benchmark
    TRANSIT_OPEX_PMI  = 1.00   # optimal operating cost per passenger mile ($5/trip ÷ 5mi avg)
    TRANSIT_SUBSIDY   = 0.00   # showing operating only — capital handled separately
    TRANSIT_SPEED     = 18     # mph average (BRT/LRT with stops)
    TRANSIT_WALK_MIN  = 8      # minutes walk each end (to/from stop)
    TRANSIT_WAIT_MIN  = 7      # average wait time (10-min headway ÷ 2)
    TRANSIT_FARE_PMI  = 0.50   # $2.50 fare ÷ 5mi avg trip
    
    ANNUAL_COMMUTE_DAYS = 250

    # ── Cost functions ────────────────────────────────────────────────────────────
    
    def car_costs_per_mile(trip_miles, annual_miles=15_000):
        """All-in car cost per mile at a given one-way trip distance."""
        # Fixed costs allocated per mile
        fixed_pmi = (CAR_FIXED_YR + CAR_INSURANCE_YR + CAR_TAXES_YR) / annual_miles
    
        # Variable costs
        variable_pmi = CAR_VARIABLE_PMI
    
        # Subsidy
        subsidy_pmi = HIGHWAY_SUBSIDY_PMI
    
        # Time value: in-vehicle time at VOT_DRIVING
        speed = CAR_SPEED_SHORT if trip_miles < 10 else CAR_SPEED_LONG
        drive_hrs_per_mile = 1 / speed
        time_cost_pmi = drive_hrs_per_mile * MI_HOURLY * VOT_DRIVING
    
        return {
            "individual":  fixed_pmi + variable_pmi,
            "subsidy":     subsidy_pmi,
            "time_value":  time_cost_pmi,
            "total":       fixed_pmi + variable_pmi + subsidy_pmi + time_cost_pmi,
        }
    
    
    def transit_costs_per_mile(trip_miles):
        """All-in transit cost per mile at optimal utilisation."""
        # Operating cost per mile (from tier model benchmark)
        operating_pmi = TRANSIT_OPEX_PMI
    
        # No infrastructure subsidy shown here — capital is explicit in tier model
        subsidy_pmi = 0.0
    
        # Time value — three components per USDOT guidance
        # 1. Walk time (both ends): valued at 100% wage
        walk_hrs  = (TRANSIT_WALK_MIN * 2) / 60
        walk_cost = walk_hrs * MI_HOURLY * VOT_WALK_WAIT   # total, not per-mile
    
        # 2. Wait time: valued at 100% wage
        wait_hrs  = TRANSIT_WAIT_MIN / 60
        wait_cost = wait_hrs * MI_HOURLY * VOT_WALK_WAIT   # total
    
        # 3. In-vehicle ride: 50% wage, discounted by productivity
        ride_hrs  = trip_miles / TRANSIT_SPEED
        ride_cost = ride_hrs * MI_HOURLY * VOT_TRANSIT_RIDE * (1 - PRODUCTIVITY_DISC)
    
        # Convert fixed overhead (walk+wait) to per-mile
        walk_wait_pmi = (walk_cost + wait_cost) / trip_miles
        ride_pmi      = ride_cost / trip_miles
    
        time_cost_pmi = walk_wait_pmi + ride_pmi
    
        return {
            "individual":  operating_pmi,
            "subsidy":     subsidy_pmi,
            "time_value":  time_cost_pmi,
            "total":       operating_pmi + subsidy_pmi + time_cost_pmi,
        }

    # ── Compute across distance range ─────────────────────────────────────────────
    
    distances   = np.linspace(1, 40, 200)
    car_total   = [car_costs_per_mile(d)["total"]     for d in distances]
    car_indiv   = [car_costs_per_mile(d)["individual"] for d in distances]
    car_sub     = [car_costs_per_mile(d)["subsidy"]    for d in distances]
    car_time    = [car_costs_per_mile(d)["time_value"] for d in distances]
    tr_total    = [transit_costs_per_mile(d)["total"]     for d in distances]
    tr_indiv    = [transit_costs_per_mile(d)["individual"] for d in distances]
    tr_time     = [transit_costs_per_mile(d)["time_value"] for d in distances]
    
    # Scenario points: 5, 15, 30 miles
    scenario_miles = [5, 15, 30]
    scenario_labels= ["Short (5 mi)\nUrban spoke", "Medium (15 mi)\nSuburban", "Long (30 mi)\nIntercity"]

    # ── Plot 29: Three-panel comparison ──────────────────────────────────────────
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharey=False)
    fig.patch.set_facecolor('white')
    
    for ax, dist, label in zip(axes, scenario_miles, scenario_labels):
        ax.set_facecolor('#f8f8f8')
    
        car = car_costs_per_mile(dist)
        tr  = transit_costs_per_mile(dist)
    
        modes   = ['Car\nindividual', 'Car\nsubsidy', 'Car\ntime value',
                'Transit\noperating', 'Transit\ntime value']
        values  = [car['individual'], car['subsidy'], car['time_value'],
                tr['individual'],  tr['time_value']]
        colors  = [CAR_COLOR, WALK_COLOR, '#9b59b6',
                TRANSIT_COLOR, '#5dade2']
    
        # Grouped: car total bar, transit total bar, then breakdown
        x       = np.array([0, 0.5, 1.0, 1.7, 2.2])
        bars    = ax.bar(x, values, width=0.42,
                        color=colors, edgecolor='white', linewidth=0.5)
    
        # Total brackets
        car_tot = car['total']
        tr_tot  = tr['total']
        ax.plot([0-0.21, 1.0+0.21], [car_tot, car_tot], color=CAR_COLOR,
                lw=2, ls='--', alpha=0.7)
        ax.plot([1.7-0.21, 2.2+0.21], [tr_tot, tr_tot], color=TRANSIT_COLOR,
                lw=2, ls='--', alpha=0.7)
    
        ax.text(0.5,  car_tot + 0.05, f"Car total:\n${car_tot:.2f}/mi",
                ha='center', fontsize=9, color=CAR_COLOR, fontweight='500')
        ax.text(1.95, tr_tot  + 0.05, f"Transit total:\n${tr_tot:.2f}/mi",
                ha='center', fontsize=9, color=TRANSIT_COLOR, fontweight='500')
    
        for bar, val in zip(bars, values):
            if val > 0.04:
                ax.text(bar.get_x() + bar.get_width()/2,
                        val/2 + bar.get_y(),
                        f"${val:.2f}", ha='center', va='center',
                        fontsize=8, color='white', fontweight='500')
    
        ax.set_xticks(x)
        ax.set_xticklabels(modes, fontsize=8.5)
        ax.set_ylabel("Cost per mile ($)" if ax is axes[0] else "")
        ax.set_title(label, fontsize=12, pad=8)
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
        ax.grid(axis='y', color='white', linewidth=1.2)
        ax.grid(axis='x', visible=False)
    
        # Advantage annotation
        adv = car_tot - tr_tot
        color_adv = '#4caf50' if adv > 0 else '#c0392b'
        sign = 'Transit saves' if adv > 0 else 'Car saves'
        ax.text(0.98, 0.02, f"{sign}\n${abs(adv):.2f}/mi",
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=9, color=color_adv,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                        edgecolor=color_adv, alpha=0.9))
    
    legend_patches = [
        mpatches.Patch(color=CAR_COLOR,     label='Car — individual visible costs'),
        mpatches.Patch(color=WALK_COLOR,    label='Car — infrastructure subsidy'),
        mpatches.Patch(color='#9b59b6',     label='Car — time value (driving)'),
        mpatches.Patch(color=TRANSIT_COLOR, label='Transit — operating cost'),
        mpatches.Patch(color='#5dade2',     label='Transit — time value (walk+wait+ride)'),
    ]
    fig.legend(handles=legend_patches, fontsize=9, loc='lower center',
            ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Car vs transit — all-in cost per mile  (Michigan, 2024$)\n"
                "Matching USDOT VOT methodology applied to both modes across three commute distances",
                fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot29_cost_comparison_range.png",
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plot29_cost_comparison_range.png")
    
    # Also build the crossover line chart
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor('#f8f8f8')
    
    ax.fill_between(distances, car_total, tr_total,
                    where=np.array(car_total) > np.array(tr_total),
                    alpha=0.12, color=TRANSIT_COLOR, label='Transit advantage zone')
    ax.fill_between(distances, car_total, tr_total,
                    where=np.array(car_total) <= np.array(tr_total),
                    alpha=0.12, color=CAR_COLOR, label='Car advantage zone')
    
    ax.plot(distances, car_total,  color=CAR_COLOR,     lw=2.5, label='Car — all-in cost/mile')
    ax.plot(distances, tr_total,   color=TRANSIT_COLOR,  lw=2.5, label='Transit — all-in cost/mile')
    ax.plot(distances, car_indiv,  color=CAR_COLOR,     lw=1.2, ls='--', alpha=0.5,
            label='Car — individual only')
    ax.plot(distances, tr_indiv,   color=TRANSIT_COLOR,  lw=1.2, ls='--', alpha=0.5,
            label='Transit — operating only')
    
    # Crossover
    crossover = distances[np.argmin(np.abs(np.array(car_total) - np.array(tr_total)))]
    ax.axvline(crossover, color='#888888', lw=1.5, ls=':', alpha=0.8)
    ax.text(crossover + 0.5, max(car_total)*0.92,
            f"Crossover\n~{crossover:.0f} miles",
            fontsize=9, color='#555555')
    
    # Scenario markers
    for d, lbl in zip(scenario_miles, ['Short\n(5mi)', 'Medium\n(15mi)', 'Long\n(30mi)']):
        ax.axvline(d, color='#cccccc', lw=1, ls='-', alpha=0.6)
        ax.text(d + 0.3, min(tr_total)*1.05, lbl, fontsize=8, color='#888888')
    
    ax.set_xlabel("One-way trip distance (miles)")
    ax.set_ylabel("All-in cost per mile ($)")
    ax.set_title("Cost per mile across all commute distances — car vs optimal transit (Michigan)\n"
                "Car fixed costs dominate short trips; transit walk/wait overhead dominates short transit trips",
                fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.legend(fontsize=9, ncol=2)
    ax.set_xlim(1, 40)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot29b_cost_crossover.png", dpi=150)
    plt.close()
    print("  Saved: plot29b_cost_crossover.png")

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 2 — DETROIT CORRIDOR MAP
    # ═══════════════════════════════════════════════════════════════════════════
    
    print("\nBuilding Detroit corridor map...")
    
    # Load DDOT routes
    ddot = gpd.read_file('data/detroit dot/DDOT_Bus_Routes_shapefile/DDOT_Bus_Routes.shp').to_crs(epsg=4326)
    
    # Key corridors we're proposing to upgrade
    UPGRADE_ROUTES = {
        4:  ("Woodward",     "light_rail"),
        2:  ("Michigan Ave", "brt"),
        6:  ("Gratiot",      "brt"),
        3:  ("Grand River",  "light_rail"),
    }
    # Telegraph (US-24) is not in DDOT — it's a SMART corridor, draw manually
    TELEGRAPH = LineString([(-83.271, 41.900), (-83.271, 42.470)])
    
    ddot["is_upgrade"] = ddot["route_numb"].isin(UPGRADE_ROUTES.keys())
    ddot["upgrade_mode"] = ddot["route_numb"].map(
        {k: v[1] for k, v in UPGRADE_ROUTES.items()})
    
    # Detroit metro approximate bounding box
    DET_BBOX = (-83.45, 42.20, -82.85, 42.55)
    
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_facecolor('#e8f0f7')
    
    # Draw background: simplified Detroit area outline using DDOT convex hull
    hull = ddot.geometry.unary_union.convex_hull.buffer(0.05)
    hull_gdf = gpd.GeoDataFrame(geometry=[hull], crs="EPSG:4326")
    hull_gdf.plot(ax=ax, color='#f5f0eb', edgecolor='#cccccc', linewidth=0.5)
    
    # All DDOT routes (background)
    ddot[~ddot["is_upgrade"]].plot(
        ax=ax, color=EXIST_COLOR, linewidth=0.8, alpha=0.4, label='Existing DDOT bus routes')
    
    # Proposed upgrade corridors — light rail
    lr_routes = ddot[ddot["is_upgrade"] & (ddot["upgrade_mode"] == "light_rail")]
    if len(lr_routes):
        lr_routes.plot(ax=ax, color="#c0392b", linewidth=3.5,
                    label='Proposed light rail (Woodward, Grand River)')
    
    # Proposed upgrade corridors — BRT
    brt_routes = ddot[ddot["is_upgrade"] & (ddot["upgrade_mode"] == "brt")]
    if len(brt_routes):
        brt_routes.plot(ax=ax, color=UPGRADE_COLOR, linewidth=3.5,
                        label='Proposed BRT (Michigan Ave, Gratiot)')
    
    # Telegraph (manual)
    tel_gdf = gpd.GeoDataFrame(geometry=[TELEGRAPH], crs="EPSG:4326")
    tel_gdf.plot(ax=ax, color=UPGRADE_COLOR, linewidth=3.5, linestyle='--')
    ax.annotate("Telegraph Rd\n(BRT proposed)", xy=(-83.271, 42.18),
                fontsize=8, color=UPGRADE_COLOR, ha='center')
    
    # City centre marker
    ax.scatter([-83.045], [42.331], s=80, color='#2c3e50',
            zorder=10, marker='*')
    ax.annotate("Downtown\nDetroit", xy=(-83.045, 42.331),
                xytext=(-83.010, 42.310), fontsize=8.5, color='#2c3e50',
                arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=0.8))
    
    # Route labels for upgraded corridors
    route_label_pts = {
        "Woodward":     (-83.048, 42.42),
        "Michigan Ave": (-83.22,  42.265),
        "Gratiot":      (-82.97,  42.40),
        "Grand River":  (-83.22,  42.38),
    }
    for name, (lx, ly) in route_label_pts.items():
        mode = "LRT" if name in ("Woodward","Grand River") else "BRT"
        color = "#c0392b" if mode == "LRT" else UPGRADE_COLOR
        ax.annotate(f"{name}\n({mode})", xy=(lx, ly), fontsize=8,
                    color=color, fontweight='500',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                            edgecolor=color, alpha=0.85))
    
    ax.set_xlim(DET_BBOX[0], DET_BBOX[2])
    ax.set_ylim(DET_BBOX[1], DET_BBOX[3])
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Detroit metro — proposed transit upgrade corridors\n"
                "Existing DDOT network with proposed light rail and BRT investments",
                fontsize=13, pad=12)
    ax.grid(True, color='white', linewidth=0.8, alpha=0.5)
    
    legend_elements = [
        mlines.Line2D([], [], color=EXIST_COLOR,  lw=1.5, alpha=0.6,
                    label='Existing DDOT bus routes'),
        mlines.Line2D([], [], color='#c0392b',    lw=3,
                    label='Proposed light rail (Woodward, Grand River)'),
        mlines.Line2D([], [], color=UPGRADE_COLOR, lw=3,
                    label='Proposed BRT (Michigan Ave, Gratiot, Telegraph)'),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot30_detroit_corridor_map.png", dpi=150)
    plt.close()
    print("  Saved: plot30_detroit_corridor_map.png")

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 3 — MICHIGAN STATEWIDE MAP
    # ═══════════════════════════════════════════════════════════════════════════
    
    print("\nBuilding Michigan statewide map...")
    
    # Michigan boundary
    mi_lower_coords = [
        (-84.807, 41.696), (-84.131, 41.700), (-83.456, 41.733),
        (-83.192, 42.231), (-83.122, 42.621), (-83.055, 42.929),
        (-82.940, 43.456), (-82.740, 43.881), (-82.519, 45.350),
        (-82.548, 45.741), (-82.889, 45.964), (-83.138, 46.009),
        (-83.442, 45.994), (-83.593, 45.817), (-84.119, 45.982),
        (-84.544, 45.888), (-84.807, 45.775), (-84.807, 41.696),
    ]
    mi_upper_coords = [
        (-84.807, 45.775), (-85.623, 45.900), (-86.471, 46.050),
        (-87.107, 45.900), (-87.589, 45.950), (-88.059, 46.100),
        (-88.973, 46.400), (-90.418, 46.566), (-89.089, 48.185),
        (-88.380, 48.303), (-87.589, 48.190), (-86.592, 47.539),
        (-85.869, 46.680), (-85.031, 46.153), (-84.142, 46.512),
        (-83.970, 46.031), (-83.593, 45.817), (-84.119, 45.982),
        (-84.544, 45.888), (-84.807, 45.775),
    ]
    lower  = Polygon(mi_lower_coords).buffer(0)
    upper  = Polygon(mi_upper_coords).buffer(0)
    mi_geo = unary_union([lower, upper])
    mi_gdf = gpd.GeoDataFrame({"name": ["Michigan"]}, geometry=[mi_geo], crs="EPSG:4326")
    
    # City coordinates
    cities = {
        "Detroit":       (-83.045, 42.331),
        "Ann Arbor":     (-83.743, 42.281),
        "Lansing":       (-84.555, 42.732),
        "Grand Rapids":  (-85.668, 42.963),
        "Flint":         (-83.688, 43.013),
    }
    
    # Tier 1 corridors — LEHD-derived daily commuter flows (bidirectional)
    corridors = [
        {
            "name":    "Detroit ↔ Ann Arbor",
            "highway": "I-94",
            "from":    "Detroit",
            "to":      "Ann Arbor",
            "daily_riders": 3606,
            "mode":    "Commuter rail",
        },
        {
            "name":    "Detroit ↔ Lansing",
            "highway": "I-96",
            "from":    "Detroit",
            "to":      "Lansing",
            "daily_riders": 1922,
            "mode":    "Commuter rail",
        },
        {
            "name":    "Lansing ↔ Grand Rapids",
            "highway": "I-96",
            "from":    "Lansing",
            "to":      "Grand Rapids",
            "daily_riders": 1280,
            "mode":    "Commuter rail",
        },
        {
            "name":    "Detroit ↔ Flint",
            "highway": "I-75",
            "from":    "Detroit",
            "to":      "Flint",
            "daily_riders": 1082,
            "mode":    "Commuter rail",
        },
    ]
    
    # Scale line width and color to daily rider demand
    max_riders = max(c["daily_riders"] for c in corridors)
    
    fig, ax = plt.subplots(figsize=(11, 12))
    ax.set_facecolor('#d6e8f5')
    
    # Michigan boundary
    mi_gdf.plot(ax=ax, color='#f0ede8', edgecolor='#999999', linewidth=1.2)
    
    # Draw corridors
    cmap = plt.cm.Blues
    for c in corridors:
        p1 = cities[c["from"]]
        p2 = cities[c["to"]]
        lw = 2 + (c["daily_riders"] / max_riders) * 6
        alpha_val = 0.6 + (c["daily_riders"] / max_riders) * 0.4
    
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                color=TIER1_COLOR, linewidth=lw, alpha=alpha_val,
                solid_capstyle='round', zorder=4)
    
        # Midpoint label
        mx = (p1[0] + p2[0]) / 2
        my = (p1[1] + p2[1]) / 2
        offset_x = 0.18 if p1[0] < p2[0] else -0.18
        ax.annotate(
            f"{c['highway']}\n{c['daily_riders']:,} riders/day",
            xy=(mx, my), xytext=(mx + offset_x, my + 0.06),
            fontsize=8, color=TIER1_COLOR, ha='center',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                    edgecolor=TIER1_COLOR, alpha=0.88),
            arrowprops=dict(arrowstyle='-', color=TIER1_COLOR, lw=0.7),
        )
    
    # City dots and labels
    label_offsets = {
        "Detroit":      (0.15, -0.08),
        "Ann Arbor":    (-0.05, -0.12),
        "Lansing":      (0.15, 0.05),
        "Grand Rapids": (-0.20, 0.05),
        "Flint":        (0.15, 0.05),
    }
    for city, (cx, cy) in cities.items():
        ax.scatter(cx, cy, s=100, color='#2c3e50', zorder=8,
                edgecolors='white', linewidths=1)
        ox, oy = label_offsets.get(city, (0.1, 0.05))
        ax.annotate(city, xy=(cx, cy), xytext=(cx + ox, cy + oy),
                    fontsize=10, color='#2c3e50', fontweight='500',
                    arrowprops=dict(arrowstyle='-', color='#aaaaaa', lw=0.6))
    
    # Detroit metro box
    from matplotlib.patches import FancyArrowPatch, Rectangle
    det_box = Rectangle((-83.45, 42.20), 0.60, 0.35,
                        linewidth=1.5, edgecolor=UPGRADE_COLOR,
                        facecolor='none', linestyle='--', zorder=5)
    ax.add_patch(det_box)
    ax.annotate("Detroit metro\n(Tier 2 urban network)", xy=(-83.15, 42.20),
                xytext=(-83.15, 42.08), fontsize=8.5, color=UPGRADE_COLOR,
                ha='center',
                arrowprops=dict(arrowstyle='->', color=UPGRADE_COLOR, lw=1))
    
    # Legend
    lw_legend = [
        mlines.Line2D([], [], color=TIER1_COLOR, lw=5, alpha=0.9,
                    label='High demand corridor (3,600+ riders/day)'),
        mlines.Line2D([], [], color=TIER1_COLOR, lw=2.5, alpha=0.7,
                    label='Lower demand corridor (1,000+ riders/day)'),
        mlines.Line2D([], [], color=UPGRADE_COLOR, lw=2, ls='--',
                    label='Detroit metro urban network area'),
    ]
    ax.legend(handles=lw_legend, fontsize=9, loc='lower left')
    
    ax.set_xlim(-91.0, -82.0)
    ax.set_ylim(41.5, 48.5)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Michigan — proposed Tier 1 intercity transit corridors\n"
                "Line width proportional to modeled daily ridership (LEHD + AADT diversion)",
                fontsize=13, pad=12)
    ax.grid(True, color='white', linewidth=0.8, alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot31_michigan_statewide_map.png", dpi=150)
    plt.close()
    print("  Saved: plot31_michigan_statewide_map.png")
    
    print("\nDone — all 4 outputs saved.")

if __name__ == "__main__":
    main()

