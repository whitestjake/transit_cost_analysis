
# run_all.py
import src.analysis as analysis
import src.benchmark as benchmark
import src.synthetic_control as synthetic_control
import src.tier_model as tier_model
import src.monte_carlo as monte_carlo
import src.car_cost_model as car_cost_model
import src.mi_maps_comparison as mi_maps_comparison
import src.mi_models as models
import src.cost_growth as cost_growth

if __name__ == "__main__":
    print("Step 1: NTD data cleaning...")
    analysis.main()

    print("Step 2: Benchmark model...")
    benchmark.main()

    print("Step 3: Synthetic control...")
    synthetic_control.main()

    print("Step 4: Tier model...")
    tier_model.main()

    print("Step 5: Monte Carlo...")
    monte_carlo.main()

    print("Step 6: Car cost model...")
    car_cost_model.main()

    print("Step 7: Maps and comparison...")
    mi_maps_comparison.main()

    print("Step 8: Running Machine Learning Models...")
    models.main()

    print("Step 9: Running Cost Growth Models...")
    cost_growth.main()

    print("\nAll steps complete.")
