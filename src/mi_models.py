
"""
ml_models.py
=============
Machine learning layer for the Michigan transit cost analysis.

Model 1 — XGBoost cost predictor
  Predicts cost_per_trip from agency/network features
  Uses SHAP values to show which features drive cost most
  Applied to estimate what DDOT/SMART would cost under optimal conditions

Model 2 — K-means corridor clustering
  Groups Michigan corridors into High / Medium / Low viability tiers
  Features: AADT, daily ridership, capex per mile, operating cost per trip
  Produces a ranked priority map for investment sequencing

Outputs:
  ml_results.csv
  plot32_xgboost_shap.png
  plot33_xgboost_predictions.png
  plot34_corridor_clusters.png
  plot35_cluster_profiles.png
"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_absolute_error

import xgboost as xgb
import shap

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

CLUSTER_COLORS = {
    "High viability":    "#4caf50",
    "Medium viability":  "#e07b39",
    "Low viability":     "#c0392b",
}


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 1 — XGBOOST: PREDICT COST PER TRIP
# ═══════════════════════════════════════════════════════════════════════════

def run_xgboost():
    print("Running XGBoost cost prediction model...")

    # ── Load and prepare data ─────────────────────────────────────────────

    bench = pd.read_csv(f"{CLEANED_DIR}benchmark_clean.csv")

    # Exclude COVID years for cleaner signal (consistent with synthetic control)
    bench = bench[~bench["year"].isin([2020, 2021])].copy()

    # Remove QLine — outlier streetcar, not a network system
    bench = bench[bench["ntd_id"] != 50141].copy()

    # Drop rows with missing target or key features
    bench = bench.dropna(subset=["cost_per_trip", "uza_density", "pax_per_vrm",
                                  "cost_per_vrm", "farebox_recovery", "upt", "vrm"])

    print(f"  Training data: {len(bench)} agency-year observations")
    print(f"  Agencies: {bench['label'].nunique()}")
    print(f"  Years: {sorted(bench['year'].unique().tolist())}")

    # ── Feature engineering ───────────────────────────────────────────────

    # Encode mode group — Michigan targets vs NYC baseline vs density peers
    bench["is_michigan"] = bench["ntd_id"].isin([50119, 50031]).astype(int)
    bench["is_nyc"]      = (bench["ntd_id"] == 20008).astype(int)
    bench["log_upt"]     = np.log1p(bench["upt"])
    bench["log_vrm"]     = np.log1p(bench["vrm"])
    bench["log_density"] = np.log1p(bench["uza_density"])

    FEATURES = [
        "log_density",       # urban density — structural driver
        "pax_per_vrm",       # ridership utilisation — efficiency driver
        "cost_per_vrm",      # operating cost intensity — cost driver
        "farebox_recovery",  # fare revenue offset — subsidy driver
        "log_upt",           # scale of ridership
        "log_vrm",           # scale of service
        "avg_trip_miles",    # network type proxy (long = commuter rail, short = urban)
        "year",              # time trend (inflation, ridership recovery)
        "is_michigan",       # Michigan agency flag
        "is_nyc",            # NYC benchmark flag
    ]

    TARGET = "cost_per_trip"

    X = bench[FEATURES].values
    y = bench[TARGET].values

    feature_names = [
        "Urban density (log)",
        "Passengers per VRM",
        "Cost per VRM ($)",
        "Farebox recovery (%)",
        "Annual ridership (log)",
        "Annual VRM (log)",
        "Avg trip miles",
        "Year",
        "Michigan agency",
        "NYC agency",
    ]

    # ── Train / test split ────────────────────────────────────────────────

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Fit XGBoost ───────────────────────────────────────────────────────

    model = xgb.XGBRegressor(
        n_estimators    = 200,
        max_depth       = 4,
        learning_rate   = 0.05,
        subsample       = 0.8,
        colsample_bytree= 0.8,
        random_state    = 42,
        verbosity       = 0,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')

    print(f"\n  XGBoost results:")
    print(f"    Test R²:           {r2:.3f}")
    print(f"    Test MAE:          ${mae:.2f}/trip")
    print(f"    5-fold CV R²:      {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # ── SHAP values ───────────────────────────────────────────────────────

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap_mean   = np.abs(shap_values).mean(axis=0)

    # Sort by importance
    order = np.argsort(shap_mean)
    sorted_features = [feature_names[i] for i in order]
    sorted_shap     = shap_mean[order]

    # ── Plot 32: SHAP feature importance ─────────────────────────────────

    fig, ax = plt.subplots(figsize=(9, 6))

    colors = ["#1a6faf" if s > np.median(sorted_shap) else "#5ba3d9"
              for s in sorted_shap]
    bars = ax.barh(sorted_features, sorted_shap,
                   color=colors, edgecolor='white', linewidth=0.5)

    for bar, val in zip(bars, sorted_shap):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va='center', fontsize=9)

    ax.set_xlabel("Mean |SHAP value| — average impact on cost per trip ($)")
    ax.set_title("XGBoost — feature importance (SHAP values)\n"
                 "What drives cost per trip across transit agencies?",
                 fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.2f}"))

    # Stats box
    ax.text(0.97, 0.05,
            f"Test R² = {r2:.3f}\nMAE = ${mae:.2f}/trip\nCV R² = {cv_scores.mean():.3f}",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='#cccccc', alpha=0.9))

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot32_xgboost_shap.png", dpi=150)
    plt.close()
    print("  Saved: plot32_xgboost_shap.png")

    # ── Plot 33: Actual vs predicted + Michigan counterfactual ────────────

    # Predict what DDOT/SMART would cost at optimal conditions
    # "Optimal" = NYC-level pax/VRM and density, everything else held at Michigan values
    mi_rows = bench[bench["is_michigan"] == 1].copy()

    # Counterfactual: replace utilisation with NYC benchmark
    nyc_row = bench[bench["is_nyc"] == 1].iloc[-1]
    mi_counter = mi_rows.copy()
    mi_counter["pax_per_vrm"]     = nyc_row["pax_per_vrm"]
    mi_counter["farebox_recovery"]= nyc_row["farebox_recovery"]

    mi_actual_pred   = model.predict(mi_rows[FEATURES].values)
    mi_counter_pred  = model.predict(mi_counter[FEATURES].values)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    # Left: actual vs predicted scatter
    all_pred = model.predict(X)
    all_actual = y
    ax1.set_facecolor('#f8f8f8')
    ax1.scatter(all_actual, all_pred, alpha=0.6, color="#1a6faf",
                edgecolors='white', linewidths=0.5, s=50, label='All agencies')

    # Highlight Michigan
    mi_mask = bench["is_michigan"].values == 1
    ax1.scatter(all_actual[mi_mask], all_pred[mi_mask],
                color="#e07b39", s=80, zorder=6, edgecolors='white',
                label='DDOT / SMART')

    lims = [min(all_actual.min(), all_pred.min()) - 0.5,
            max(all_actual.max(), all_pred.max()) + 0.5]
    ax1.plot(lims, lims, color='#888888', lw=1.5, ls='--', label='Perfect fit')
    ax1.set_xlabel("Actual cost per trip ($)")
    ax1.set_ylabel("Predicted cost per trip ($)")
    ax1.set_title(f"Actual vs predicted\n(R² = {r2:.3f}, MAE = ${mae:.2f})",
                  fontsize=12, pad=10)
    ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.0f}"))
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.0f}"))
    ax1.legend(fontsize=9)

    # Right: Michigan actual vs model-predicted vs optimal counterfactual
    ax2.set_facecolor('#f8f8f8')
    years_mi = mi_rows["year"].values
    ax2.plot(years_mi, mi_rows["cost_per_trip"].values,
             color="#c0392b", lw=2.5, marker='o', ms=5,
             label="DDOT/SMART actual")
    ax2.plot(years_mi, mi_actual_pred,
             color="#e07b39", lw=2, ls='--',
             label="XGBoost predicted (actual inputs)")
    ax2.plot(years_mi, mi_counter_pred,
             color="#4caf50", lw=2, ls='--',
             label="Counterfactual (NYC utilisation applied)")

    ax2.axhline(3.681, color='#888888', lw=1.5, ls=':',
                label="NYC actual ($3.68/trip)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Cost per trip ($)")
    ax2.set_title("Michigan agencies: actual vs model vs optimal\n"
                  "What XGBoost predicts at NYC-level utilisation",
                  fontsize=12, pad=10)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.2f}"))
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot33_xgboost_predictions.png", dpi=150)
    plt.close()
    print("  Saved: plot33_xgboost_predictions.png")

    return model, bench, FEATURES, feature_names, shap_values, r2, mae, cv_scores


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 2 — K-MEANS: CORRIDOR VIABILITY CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════

def run_kmeans():
    print("\nRunning K-means corridor clustering...")

    tier = pd.read_csv(f"{CLEANED_DIR}tier_model_results.csv")

    # ── Features for clustering ───────────────────────────────────────────
    # Higher AADT and ridership = more viable
    # Lower capex per mile and lower cost per trip = more viable

    tier["capex_per_mile"] = tier["capex_M"] / tier["miles"]
    tier["riders_per_mile"]= tier["daily_riders"] / tier["miles"]

    # Normalise AADT (thousands) for scaling
    tier["aadt_k"] = tier["aadt"] / 1000

    CLUSTER_FEATURES = [
        "aadt_k",           # corridor traffic volume (demand signal)
        "riders_per_mile",  # ridership intensity
        "capex_per_mile",   # build cost intensity (lower = more viable)
        "opex_cpt",         # operating cost at optimal (lower = more viable)
    ]

    FEATURE_LABELS = [
        "AADT (thousands)",
        "Daily riders per mile",
        "Capital cost per mile ($M)",
        "Operating cost per trip ($)",
    ]

    X_cl = tier[CLUSTER_FEATURES].values

    # ── Scale features ────────────────────────────────────────────────────

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_cl)

    # ── Fit K-means (k=3) ─────────────────────────────────────────────────

    # Elbow check first to validate k=3
    inertias = []
    for k in range(1, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    tier["cluster"] = kmeans.fit_predict(X_scaled)

    # ── Label clusters by viability ───────────────────────────────────────
    # Rank clusters by average daily riders (highest = most viable)
    cluster_rank = (tier.groupby("cluster")["daily_riders"]
                    .mean()
                    .sort_values(ascending=False))
    rank_map = {
        cluster_rank.index[0]: "High viability",
        cluster_rank.index[1]: "Medium viability",
        cluster_rank.index[2]: "Low viability",
    }
    tier["viability"] = tier["cluster"].map(rank_map)

    print(f"\n  K-means results (k=3):")
    print(f"  Final inertia: {kmeans.inertia_:.2f}")
    summary = tier.groupby("viability")[
        ["aadt", "daily_riders", "capex_per_mile", "opex_cpt", "total_cpt"]
    ].mean().round(1)
    print(summary.to_string())

    print("\n  Corridor assignments:")
    for _, row in tier.sort_values("viability").iterrows():
        print(f"    [{row['viability']:<18}] {row['corridor']}")

    # ── Plot 34: Corridor cluster scatter ─────────────────────────────────

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor('#f8f8f8')

    for viability, grp in tier.groupby("viability"):
        color = CLUSTER_COLORS[viability]
        # Bubble size proportional to AADT
        sizes = (grp["aadt"] / grp["aadt"].max() * 400).clip(lower=80)
        ax.scatter(grp["capex_per_mile"], grp["daily_riders"],
                   s=sizes, color=color, alpha=0.85,
                   edgecolors='white', linewidths=1,
                   label=viability, zorder=5)
        for _, row in grp.iterrows():
            ax.annotate(
                row["corridor"].replace("Detroit ↔ ", "Det–")
                               .replace("Lansing ↔ ", "Lns–")
                               .replace(" Ave","").replace(" Rd",""),
                xy=(row["capex_per_mile"], row["daily_riders"]),
                xytext=(4, 4), textcoords="offset points",
                fontsize=8.5, color=color,
            )

    ax.set_xlabel("Capital cost per mile ($M)")
    ax.set_ylabel("Projected daily ridership")
    ax.set_title("K-means corridor clustering — investment viability tiers\n"
                 "Bubble size proportional to AADT; position shows cost vs ridership trade-off",
                 fontsize=13, pad=12)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}M"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    legend_patches = [
        mpatches.Patch(color=CLUSTER_COLORS[v], label=v)
        for v in ["High viability", "Medium viability", "Low viability"]
    ]
    ax.legend(handles=legend_patches, fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot34_corridor_clusters.png", dpi=150)
    plt.close()
    print("  Saved: plot34_corridor_clusters.png")

    # ── Plot 35: Cluster profile radar / bar chart ────────────────────────

    fig, axes = plt.subplots(1, 3, figsize=(14, 6))
    fig.patch.set_facecolor('white')

    viability_order = ["High viability", "Medium viability", "Low viability"]
    profile_metrics = {
        "Avg AADT\n(thousands)":         ("aadt_k",          False),
        "Avg daily\nriders/mile":        ("riders_per_mile",  False),
        "Avg capex/mile\n($M)":          ("capex_per_mile",   True),   # lower = better
        "Avg operating\ncost/trip ($)":  ("opex_cpt",         True),   # lower = better
        "Avg total 30yr\ncost ($B)":     ("total_30yr_M",     True),   # lower = better (in $M)
    }

    for ax, viability in zip(axes, viability_order):
        ax.set_facecolor('#f8f8f8')
        grp = tier[tier["viability"] == viability]
        color = CLUSTER_COLORS[viability]

        labels = list(profile_metrics.keys())
        values = []
        for label, (col, lower_better) in profile_metrics.items():
            if col == "total_30yr_M":
                values.append(grp[col].mean() / 1000)   # convert to $B
            elif col == "aadt_k":
                values.append(grp["aadt"].mean() / 1000)
            else:
                values.append(grp[col].mean())

        bars = ax.bar(labels, values, color=color,
                      edgecolor='white', linewidth=0.5, alpha=0.85)
        for bar, val in zip(bars, values):
            fmt = f"${val:,.1f}B" if "30yr" in bar.get_x().__class__.__name__ else f"{val:,.1f}"
            # Simpler label
            if val > 1000:
                lbl = f"${val/1000:.1f}B"
            elif val > 100:
                lbl = f"${val:,.0f}M"
            elif val > 10:
                lbl = f"{val:,.0f}"
            else:
                lbl = f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width()/2,
                    val + max(values) * 0.02,
                    lbl, ha='center', va='bottom', fontsize=8.5)

        ax.set_title(viability, fontsize=11, color=color, pad=8, fontweight='500')
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(axis='y', color='white', linewidth=1.2)
        ax.grid(axis='x', visible=False)

        # Corridor list
        corridors_in_cluster = grp["corridor"].tolist()
        ax.text(0.5, -0.28,
                "\n".join(c.replace("Detroit ↔ ","Det–")
                           .replace("Lansing ↔ ","Lns–") for c in corridors_in_cluster),
                transform=ax.transAxes, ha='center', va='top',
                fontsize=8, color='#555555', style='italic')

    fig.suptitle("Corridor viability cluster profiles\n"
                 "K-means (k=3) grouping by demand, cost, and capital intensity",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot35_cluster_profiles.png",
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plot35_cluster_profiles.png")

    # ── Elbow plot (appendix quality) ─────────────────────────────────────

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_facecolor('#f8f8f8')
    ax.plot(range(1, 7), inertias, color="#1a6faf", lw=2.5,
            marker='o', ms=7, markerfacecolor='white', markeredgewidth=2)
    ax.axvline(3, color='#e07b39', lw=1.5, ls='--', label='k=3 selected')
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_title("K-means elbow plot — corridor clustering\nk=3 selected at elbow",
                 fontsize=12, pad=10)
    ax.legend(fontsize=9)
    ax.set_xticks(range(1, 7))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}plot35b_kmeans_elbow.png", dpi=150)
    plt.close()
    print("  Saved: plot35b_kmeans_elbow.png")

    return tier


# ═══════════════════════════════════════════════════════════════════════════
# EXPORT RESULTS
# ═══════════════════════════════════════════════════════════════════════════

def export_results(tier_clustered, r2, mae, cv_scores):
    summary = pd.DataFrame({
        "metric": [
            "XGBoost test R²",
            "XGBoost test MAE ($/trip)",
            "XGBoost 5-fold CV R² mean",
            "XGBoost 5-fold CV R² std",
            "K-means k",
            "K-means final inertia",
            "High viability corridors",
            "Medium viability corridors",
            "Low viability corridors",
        ],
        "value": [
            round(r2, 3),
            round(mae, 2),
            round(cv_scores.mean(), 3),
            round(cv_scores.std(), 3),
            3,
            "see model",
            ", ".join(tier_clustered[tier_clustered["viability"]=="High viability"]["corridor"].tolist()),
            ", ".join(tier_clustered[tier_clustered["viability"]=="Medium viability"]["corridor"].tolist()),
            ", ".join(tier_clustered[tier_clustered["viability"]=="Low viability"]["corridor"].tolist()),
        ]
    })
    summary.to_csv(f"{CLEANED_DIR}ml_results.csv", index=False)
    tier_clustered.to_csv(f"{CLEANED_DIR}corridor_clusters.csv", index=False)
    print(f"\n  Saved: ml_results.csv")
    print(f"  Saved: corridor_clusters.csv")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("ML MODELS — MICHIGAN TRANSIT ANALYSIS")
    print("=" * 60)

    model, bench, features, feature_names, shap_vals, r2, mae, cv = run_xgboost()
    tier_clustered = run_kmeans()
    export_results(tier_clustered, r2, mae, cv)

    print("\n" + "=" * 60)
    print("ML SUMMARY")
    print("=" * 60)
    print(f"  XGBoost R²:  {r2:.3f}  |  MAE: ${mae:.2f}/trip")
    print(f"  CV R²:       {cv.mean():.3f} ± {cv.std():.3f}")
    print(f"\n  Corridor viability tiers:")
    for v in ["High viability", "Medium viability", "Low viability"]:
        corr = tier_clustered[tier_clustered["viability"]==v]["corridor"].tolist()
        print(f"    {v}: {', '.join(corr)}")
    print("\nDone.")


if __name__ == "__main__":
    main()