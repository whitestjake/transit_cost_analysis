
"""
ntd_synthetic_control.py
=========================
Step 3 in the Michigan transit analysis pipeline.
Reads from benchmark_clean.csv produced by ntd_benchmark.py.
 
What this file does:
  1. Fits synthetic control weights for DDOT and SMART separately
     - Pre-period: 2015-2019 (COVID years 2020-2021 excluded)
     - Outcome: cost_per_trip
  2. Validates synthetic vs actual on post-period 2022-2024
  3. Runs bootstrap to produce uncertainty bands
  4. Projects counterfactual trajectory to 2035
  5. Quantifies the investment gap — what Michigan left on the table
 
Outputs:
  synthetic_control_results.csv
  plot9_ddot_synthetic.png
  plot10_smart_synthetic.png
  plot11_investment_gap.png
  plot12_projection_2035.png
"""
 
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

from scipy.optimize import minimize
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
    
    PRE_YEARS  = [2015, 2016, 2017, 2018, 2019]
    POST_YEARS = [2022, 2023, 2024]
    ALL_YEARS  = PRE_YEARS + POST_YEARS
    PROJECT_TO = 2035
    
    # Donor pool — agencies used to construct synthetic Michigan
    # Excludes: QLine (not a network), Salt Lake City (erratic pre-period)
    # Michigan peers excluded from donor pool (too similar / too small)
    DONOR_IDS = {
        20008: "NYC MTA",
        30019: "Chicago CTA",
        40022: "Cleveland RTA",
        50008: "Minneapolis Metro Transit",
        30006: "Portland TriMet",
    }
    
    TARGET_IDS = {
        50119: "DDOT",
        50031: "SMART",
    }
    
    OUTCOME = "cost_per_trip"
    
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "#f8f8f8",
        "axes.grid":        True,
        "grid.color":       "white",
        "grid.linewidth":   1.2,
        "font.size":        11,
    })
    
    TARGET_COLORS = {50119: "#1a6faf", 50031: "#e07b39"}
    SYNTH_COLOR   = "#4caf50"
    PROJECT_COLOR = "#9c27b0"


    # ── STEP 1: LOAD & PREPARE ───────────────────────────────────────────────────
    
    print("Loading benchmark_clean.csv...")
    df = pd.read_csv(f"{CLEANED_DIR}benchmark_clean.csv")
    
    # Keep only years we use (excludes 2020, 2021)
    df = df[df["year"].isin(ALL_YEARS)].copy()
    
    all_ids = list(DONOR_IDS.keys()) + list(TARGET_IDS.keys())
    df = df[df["ntd_id"].isin(all_ids)].copy()
    
    print(f"  Agencies: {df['ntd_id'].nunique()}  |  Years: {sorted(df['year'].unique())}")
    
    # Pivot to wide: rows=year, cols=ntd_id, values=cost_per_trip
    pivot = df.pivot(index="year", columns="ntd_id", values=OUTCOME)
    print(f"\nPivot table (cost_per_trip):")
    print(pivot.round(2).to_string())


    # ── STEP 2: SYNTHETIC CONTROL WEIGHT OPTIMISER ───────────────────────────────
    
    def fit_synthetic_control(target_id, donor_ids, pivot, pre_years):
        """
        Find donor weights W that minimise the pre-period MSE between
        the target agency and its synthetic counterpart.
    
        Constraints:
        - All weights >= 0
        - Weights sum to 1
        Returns: weights dict, synthetic series (pre + post), pre-period MSE
        """
        target_pre  = pivot.loc[pre_years, target_id].values
        donor_pre   = pivot.loc[pre_years, donor_ids].values   # shape: (n_years, n_donors)
    
        n_donors = len(donor_ids)
    
        def objective(w):
            synth = donor_pre @ w
            return np.mean((target_pre - synth) ** 2)
    
        # Initial guess: equal weights
        w0 = np.ones(n_donors) / n_donors
    
        # Constraints: sum to 1, all >= 0
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        bounds = [(0, 1)] * n_donors
    
        result = minimize(objective, w0, method="SLSQP",
                        bounds=bounds, constraints=constraints,
                        options={"ftol": 1e-10, "maxiter": 1000})
    
        weights = result.x
        pre_mse = result.fun
    
        # Apply weights to full period (pre + post)
        donor_full  = pivot.loc[ALL_YEARS, donor_ids].values
        synth_full  = donor_full @ weights
    
        synth_series = pd.Series(synth_full, index=ALL_YEARS)
    
        return dict(zip(donor_ids, weights)), synth_series, pre_mse

    # ── STEP 3: BOOTSTRAP UNCERTAINTY BANDS ──────────────────────────────────────
    
    def bootstrap_synthetic(target_id, donor_ids, pivot, pre_years, all_years,
                            n_boot=500, seed=42):
        """
        Resample pre-period years with replacement and refit weights each time.
        Returns lower and upper 95% bands for the synthetic series.
        """
        rng = np.random.default_rng(seed)
        boot_series = []
    
        for _ in range(n_boot):
            boot_years = rng.choice(pre_years, size=len(pre_years), replace=True).tolist()
            target_pre = pivot.loc[boot_years, target_id].values
            donor_pre  = pivot.loc[boot_years, donor_ids].values
            n_donors   = len(donor_ids)
    
            def objective(w):
                return np.mean((target_pre - donor_pre @ w) ** 2)
    
            result = minimize(objective, np.ones(n_donors) / n_donors,
                            method="SLSQP",
                            bounds=[(0, 1)] * n_donors,
                            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
                            options={"ftol": 1e-8, "maxiter": 500})
    
            donor_full = pivot.loc[all_years, donor_ids].values
            synth      = donor_full @ result.x
            boot_series.append(synth)
    
        boot_arr = np.array(boot_series)
        lower = np.percentile(boot_arr, 2.5, axis=0)
        upper = np.percentile(boot_arr, 97.5, axis=0)
    
        return (pd.Series(lower, index=all_years),
                pd.Series(upper, index=all_years))

    # ── STEP 4: PROJECT TO 2035 ───────────────────────────────────────────────────
    
    def project_to_2035(synth_series, post_years, project_to):
        """
        Fit a linear trend on post-period synthetic values and
        extrapolate forward. Returns projected series with year index.
        """
        x = np.array(post_years)
        y = synth_series.loc[post_years].values
        slope, intercept, _, _, se = linregress(x, y)
    
        future_years = list(range(max(post_years) + 1, project_to + 1))
        projected    = slope * np.array(future_years) + intercept
    
        # Uncertainty widens linearly with distance from last observed year
        n_post  = len(post_years)
        x_mean  = np.mean(x)
        sxx     = np.sum((x - x_mean) ** 2)
        pred_se = se * np.sqrt(1 + 1/n_post +
                            (np.array(future_years) - x_mean)**2 / sxx)
    
        lower = projected - 1.96 * pred_se
        upper = projected + 1.96 * pred_se
    
        proj_series  = pd.Series(projected, index=future_years)
        proj_lower   = pd.Series(lower,     index=future_years)
        proj_upper   = pd.Series(upper,     index=future_years)
    
        return proj_series, proj_lower, proj_upper, slope

    # ── STEP 5: RUN FOR DDOT AND SMART ───────────────────────────────────────────
    
    results = {}
    donor_ids = list(DONOR_IDS.keys())
    
    for target_id, target_label in TARGET_IDS.items():
        print(f"\n{'='*55}")
        print(f"Fitting synthetic control for {target_label} ({target_id})")
        print(f"{'='*55}")
    
        weights, synth_series, pre_mse = fit_synthetic_control(
            target_id, donor_ids, pivot, PRE_YEARS
        )
    
        # Pre-period fit quality
        actual_pre  = pivot.loc[PRE_YEARS, target_id]
        synth_pre   = synth_series.loc[PRE_YEARS]
        pre_rmse    = np.sqrt(pre_mse)
        pre_r2      = 1 - np.sum((actual_pre - synth_pre)**2) / \
                        np.sum((actual_pre - actual_pre.mean())**2)
    
        print(f"\nDonor weights:")
        for did, w in weights.items():
            print(f"  {DONOR_IDS[did]:<30} {w:.4f}")
    
        print(f"\nPre-period fit:  RMSE=${pre_rmse:.4f}  R²={pre_r2:.4f}")
    
        # Post-period gap
        actual_post = pivot.loc[POST_YEARS, target_id]
        synth_post  = synth_series.loc[POST_YEARS]
        gap_post    = actual_post - synth_post
    
        print(f"\nPost-period gap (actual − synthetic):")
        for yr in POST_YEARS:
            print(f"  {yr}: actual=${actual_post[yr]:.2f}  "
                f"synth=${synth_post[yr]:.2f}  "
                f"gap=${gap_post[yr]:+.2f}")
    
        avg_gap = gap_post.mean()
        print(f"\n  Average annual gap: ${avg_gap:+.2f}/trip")
    
        # Bootstrap bands
        print(f"\nRunning bootstrap (500 iterations)...")
        boot_lower, boot_upper = bootstrap_synthetic(
            target_id, donor_ids, pivot, PRE_YEARS, ALL_YEARS
        )
    
        # Project to 2035
        proj, proj_lo, proj_hi, trend_slope = project_to_2035(
            synth_series, POST_YEARS, PROJECT_TO
        )
        print(f"  Projection slope: ${trend_slope:+.4f}/year")
    
        results[target_id] = {
            "label":        target_label,
            "weights":      weights,
            "synth":        synth_series,
            "boot_lower":   boot_lower,
            "boot_upper":   boot_upper,
            "pre_rmse":     pre_rmse,
            "pre_r2":       pre_r2,
            "gap_post":     gap_post,
            "avg_gap":      avg_gap,
            "proj":         proj,
            "proj_lower":   proj_lo,
            "proj_upper":   proj_hi,
            "trend_slope":  trend_slope,
        }

    # ── STEP 6: PLOT SYNTHETIC CONTROL — DDOT ────────────────────────────────────
    
    def plot_synthetic(target_id, res, pivot, pre_years, post_years,
                    project_to, filename):
        label  = res["label"]
        color  = TARGET_COLORS[target_id]
        actual = pivot.loc[ALL_YEARS, target_id]
        synth  = res["synth"]
        proj   = res["proj"]
    
        all_plot_years  = ALL_YEARS + list(range(max(post_years) + 1, project_to + 1))
        synth_full_y    = list(synth.values) + list(proj.values)
        proj_lower_full = list(res["boot_lower"].values) + list(res["proj_lower"].values)
        proj_upper_full = list(res["boot_upper"].values) + list(res["proj_upper"].values)
    
        fig, ax = plt.subplots(figsize=(12, 6))
    
        # Shade excluded COVID years
        ax.axvspan(2019.5, 2021.5, color="#dddddd", alpha=0.5, zorder=0,
                label="Excluded (COVID 2020–21)")
    
        # Pre/post divider
        ax.axvline(x=2019.5, color="#aaaaaa", lw=1, ls=":")
        ax.axvline(x=2021.5, color="#aaaaaa", lw=1, ls=":")
        ax.axvline(x=2024.5, color="#666666", lw=1, ls="--", alpha=0.6,
                label="Projection start (2025)")
    
        # Confidence band
        ax.fill_between(all_plot_years, proj_lower_full, proj_upper_full,
                        alpha=0.15, color=SYNTH_COLOR, label="95% uncertainty band")
    
        # Synthetic line
        ax.plot(all_plot_years[:len(ALL_YEARS)], synth_full_y[:len(ALL_YEARS)],
                color=SYNTH_COLOR, lw=2, ls="--", label="Synthetic counterfactual")
        ax.plot(all_plot_years[len(ALL_YEARS)-1:], synth_full_y[len(ALL_YEARS)-1:],
                color=PROJECT_COLOR, lw=2, ls="--", label="Projected counterfactual (2025–2035)")
    
        # Actual line
        ax.plot(ALL_YEARS, actual.values, color=color, lw=2.5,
                marker="o", ms=6, label=f"{label} actual", zorder=5)
    
        # Gap annotation on last post year
        last_yr   = max(post_years)
        gap_val   = res["gap_post"][last_yr]
        ax.annotate(
            f"Gap: ${gap_val:+.2f}/trip\nin {last_yr}",
            xy=(last_yr, actual[last_yr]),
            xytext=(last_yr - 1.5, actual[last_yr] + 1.5),
            fontsize=9, color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=1),
        )
    
        # 2035 potential annotation
        cpt_2035 = proj.iloc[-1]
        ax.annotate(
            f"Potential by 2035:\n${cpt_2035:.2f}/trip",
            xy=(project_to, cpt_2035),
            xytext=(project_to - 3, cpt_2035 + 2),
            fontsize=9, color=PROJECT_COLOR,
            arrowprops=dict(arrowstyle="->", color=PROJECT_COLOR, lw=1),
        )
    
        # Labels
        ax.text(2017, ax.get_ylim()[1] * 0.97, "Pre-period\n(fit)",
                ha="center", fontsize=9, color="#888888", va="top")
        ax.text(2023, ax.get_ylim()[1] * 0.97, "Post-period\n(validate)",
                ha="center", fontsize=9, color="#888888", va="top")
    
        ax.set_title(f"Synthetic control: {label}  (2015–2035)\n"
                    f"What could cost/trip look like with sustained investment?",
                    fontsize=13, pad=12)
        ax.set_xlabel("Year")
        ax.set_ylabel("Cost per unlinked trip ($)")
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
        ax.set_xticks(all_plot_years[::2])
        ax.legend(fontsize=9, loc="upper left")
    
        # Model stats box
        stats_txt = (f"Pre-period fit\n"
                    f"RMSE: ${res['pre_rmse']:.3f}\n"
                    f"R²: {res['pre_r2']:.3f}\n\n"
                    f"Avg post gap\n"
                    f"${res['avg_gap']:+.2f}/trip/yr")
        ax.text(0.98, 0.97, stats_txt, transform=ax.transAxes,
                fontsize=8.5, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                        edgecolor="#cccccc", alpha=0.9))
    
        plt.tight_layout()
        plt.savefig(f'{PLOTS_DIR}{filename}', dpi=150)
        plt.close()
        print(f"  Saved: {filename}")
    
    
    print("\nGenerating synthetic control plots...")
    plot_synthetic(50119, results[50119], pivot, PRE_YEARS, POST_YEARS,
                PROJECT_TO, "plot9_ddot_synthetic.png")
    plot_synthetic(50031, results[50031], pivot, PRE_YEARS, POST_YEARS,
                PROJECT_TO, "plot10_smart_synthetic.png")

    # ── STEP 7: INVESTMENT GAP PLOT ───────────────────────────────────────────────
    # Annual ridership × gap = total cost Michigan riders overpaid vs counterfactual
    
    print("\nBuilding investment gap plot...")
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    
    for ax, (target_id, res) in zip(axes, results.items()):
        label  = res["label"]
        color  = TARGET_COLORS[target_id]
    
        # Annual ridership from post-period
        upt_post = df[(df["ntd_id"] == target_id) &
                    (df["year"].isin(POST_YEARS))].set_index("year")["upt"]
    
        # Total excess cost per year = gap ($/trip) × annual riders
        excess = res["gap_post"] * upt_post
        excess_m = excess / 1e6   # in millions
    
        bars = ax.bar(POST_YEARS, excess_m,
                    color=[color if v >= 0 else "#4caf50" for v in excess_m],
                    edgecolor="white", linewidth=0.8, width=0.6)
    
        for bar, val in zip(bars, excess_m):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    val + (abs(val) * 0.03),
                    f"${val:+.1f}M", ha="center", va="bottom", fontsize=10)
    
        total = excess_m.sum()
        ax.set_title(f"{label} — excess cost vs synthetic\n"
                    f"Total 2022–2024: ${total:+.1f}M",
                    fontsize=12, pad=10)
        ax.set_xlabel("Year")
        ax.set_ylabel("Excess cost vs counterfactual ($M)")
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}M"))
        ax.axhline(0, color="#888888", lw=1)
        ax.set_xticks(POST_YEARS)
    
    fig.suptitle("Investment gap: what Michigan transit riders overpaid\n"
                "relative to the synthetic counterfactual  (2022–2024)",
                fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot11_investment_gap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: plot11_investment_gap.png")

    # ── STEP 8: COMBINED 2035 PROJECTION ─────────────────────────────────────────
    
    print("\nBuilding 2035 projection comparison...")
    
    future_years = list(range(2025, PROJECT_TO + 1))
    all_proj_years = POST_YEARS + future_years
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.axvline(x=2024.5, color="#666666", lw=1, ls="--", alpha=0.6)
    ax.text(2024.7, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 20,
            "Projection →", fontsize=9, color="#666666")
    
    for target_id, res in results.items():
        label = res["label"]
        color = TARGET_COLORS[target_id]
        actual = pivot.loc[ALL_YEARS, target_id]
    
        # Actual line
        ax.plot(ALL_YEARS, actual.values, color=color, lw=2.5,
                marker="o", ms=5, label=f"{label} actual", zorder=5)
    
        # Synthetic post + projection
        synth_post_vals = [res["synth"].loc[y] for y in POST_YEARS]
        proj_vals       = list(res["proj"].values)
        proj_lower_vals = list(res["proj_lower"].values)
        proj_upper_vals = list(res["proj_upper"].values)
    
        ax.plot(POST_YEARS + future_years,
                synth_post_vals + proj_vals,
                color=color, lw=2, ls="--", alpha=0.7,
                label=f"{label} potential trajectory")
    
        ax.fill_between(future_years, proj_lower_vals, proj_upper_vals,
                        alpha=0.1, color=color)
    
    # NYC as ceiling reference
    nyc_actual = pivot.loc[ALL_YEARS, 20008]
    ax.plot(ALL_YEARS, nyc_actual.values, color="#c0392b", lw=1.5,
            ls=":", alpha=0.7, label="NYC MTA actual (ceiling)")
    
    ax.axvspan(2019.5, 2021.5, color="#dddddd", alpha=0.4, zorder=0,
            label="Excluded (COVID)")
    
    ax.set_title("Michigan transit potential to 2035\n"
                "Actual vs synthetic counterfactual trajectory",
                fontsize=13, pad=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Cost per unlinked trip ($)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax.set_xticks(ALL_YEARS + future_years[::2])
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=9, ncol=2)
    
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot12_projection_2035.png", dpi=150)
    plt.close()
    print("  Saved: plot12_projection_2035.png")
    
    # ── STEP 9: EXPORT RESULTS ───────────────────────────────────────────────────
    
    print("\nExporting results...")
    
    rows = []
    for target_id, res in results.items():
        for yr in ALL_YEARS:
            rows.append({
                "ntd_id":         target_id,
                "label":          res["label"],
                "year":           yr,
                "actual_cpt":     pivot.loc[yr, target_id],
                "synthetic_cpt":  res["synth"].loc[yr],
                "gap":            pivot.loc[yr, target_id] - res["synth"].loc[yr],
                "boot_lower":     res["boot_lower"].loc[yr],
                "boot_upper":     res["boot_upper"].loc[yr],
                "period":         "pre" if yr in PRE_YEARS else "post",
            })
        # Add projections
        for yr, val in res["proj"].items():
            rows.append({
                "ntd_id":        target_id,
                "label":         res["label"],
                "year":          yr,
                "actual_cpt":    np.nan,
                "synthetic_cpt": val,
                "gap":           np.nan,
                "boot_lower":    res["proj_lower"].loc[yr],
                "boot_upper":    res["proj_upper"].loc[yr],
                "period":        "projection",
            })
    
    out = pd.DataFrame(rows)
    out.to_csv(f"{CLEANED_DIR}synthetic_control_results.csv", index=False)
    print("  synthetic_control_results.csv")
    
    # Print summary table
    print("\n" + "=" * 60)
    print("SYNTHETIC CONTROL SUMMARY")
    print("=" * 60)
    for target_id, res in results.items():
        print(f"\n{res['label']}")
        print(f"  Pre-period RMSE:       ${res['pre_rmse']:.3f}")
        print(f"  Pre-period R²:          {res['pre_r2']:.3f}")
        print(f"  Avg post-period gap:   ${res['avg_gap']:+.2f}/trip/yr")
        print(f"  Projected 2035 cpt:    ${res['proj'].iloc[-1]:.2f}")
        print(f"  Projection slope:      ${res['trend_slope']:+.4f}/yr")
        print(f"  Top donor weights:")
        sorted_w = sorted(res["weights"].items(), key=lambda x: x[1], reverse=True)
        for did, w in sorted_w:
            if w > 0.01:
                print(f"    {DONOR_IDS[did]:<30} {w:.3f}")
    
    print("\nDone. Ready for Monte Carlo (ntd_monte_carlo.py).")

if __name__ == "__main__":
    main()
