"""Example: Generate and save universal dataset for SC-CMAB training.

This example demonstrates how to:
1. Generate a realistic dataset with 10,000 samples
2. Save in multiple formats (CSV, JSON, Pickle)
3. Analyze dataset statistics
4. Split into train/test sets
"""

import numpy as np
from pathlib import Path
from src.data.dataset_generator import DatasetGenerator, DatasetManager


def main():
    print("\n" + "="*90)
    print("UNIVERSAL DATASET GENERATION FOR SC-CMAB RAT SELECTION")
    print("="*90)
    
    # Initialize components
    generator = DatasetGenerator(random_seed=42)
    manager = DatasetManager(data_dir="data")
    
    # Step 1: Generate dataset
    print("\n[STEP 1] Generating comprehensive dataset...")
    print("-" * 90)
    print("Scenarios included:")
    for scenario, config in generator.SCENARIOS.items():
        print(f"  • {scenario:<25} - {config['description']}")
    
    dataset = generator.generate_dataset(num_samples=10000)
    print(f"\nGenerated {len(dataset)} samples")
    
    # Step 2: Save in multiple formats
    print("\n[STEP 2] Saving dataset in multiple formats...")
    print("-" * 90)
    
    manager.save_dataset(dataset, "sc_cmab_dataset_10k", format='csv')
    manager.save_dataset(dataset, "sc_cmab_dataset_10k", format='json')
    manager.save_dataset(dataset, "sc_cmab_dataset_10k", format='pickle')
    
    print("\nSaved formats:")
    print("  • data/sc_cmab_dataset_10k.csv      (Excel/pandas compatible)")
    print("  • data/sc_cmab_dataset_10k.json     (Human readable)")
    print("  • data/sc_cmab_dataset_10k.pickle   (Python binary, fastest)")
    
    # Step 3: Print dataset summary
    print("\n[STEP 3] Dataset Statistics and Analysis")
    print("-" * 90)
    manager.print_dataset_summary(dataset)
    
    # Step 4: Create train/test split
    print("[STEP 4] Creating train/test split...")
    print("-" * 90)
    
    n_train = int(0.8 * len(dataset))
    indices = np.random.permutation(len(dataset))
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    train_dataset = [dataset[i] for i in train_indices]
    test_dataset = [dataset[i] for i in test_indices]
    
    manager.save_dataset(train_dataset, "sc_cmab_train_8k", format='csv')
    manager.save_dataset(test_dataset, "sc_cmab_test_2k", format='csv')
    
    print(f"\nTrain set: {len(train_dataset)} samples (80%)")
    print(f"Test set:  {len(test_dataset)} samples (20%)")
    print(f"\nSaved:")
    print(f"  • data/sc_cmab_train_8k.csv")
    print(f"  • data/sc_cmab_test_2k.csv")
    
    # Step 5: Generate validation subsets
    print("\n[STEP 5] Creating scenario-specific validation sets...")
    print("-" * 90)
    
    df = manager.dataset_to_dataframe(dataset)
    scenarios = df['scenario'].unique()
    
    for scenario in scenarios:
        scenario_data = [s for s in dataset if s.scenario == scenario]
        manager.save_dataset(
            scenario_data,
            f"sc_cmab_validation_{scenario}",
            format='csv'
        )
        print(f"  • {scenario:<25} {len(scenario_data):>4} samples")
    
    # Step 6: Show sample data
    print("\n[STEP 6] Sample Data Points")
    print("-" * 90)
    
    print("\nFirst sample from dataset:")
    sample = dataset[0]
    print(f"  Timestamp: {sample.timestamp}")
    print(f"  Scenario: {sample.scenario}")
    print(f"  User Speed: {sample.user_speed_kmh:.1f} km/h")
    print(f"  Location: ({sample.latitude:.2f}, {sample.longitude:.2f})")
    print(f"  Battery: {sample.battery_level:.1f}%")
    print(f"\n  Signal Strengths (RSRP in dBm):")
    print(f"    TETRA TMO:    {sample.rsrp_tetra_tmo:>8.1f}")
    print(f"    TETRA DMO:    {sample.rsrp_tetra_dmo:>8.1f}")
    print(f"    LTE:          {sample.rsrp_lte:>8.1f}")
    print(f"    5G:           {sample.rsrp_5g:>8.1f}")
    print(f"    NR-SideLink:  {sample.rsrp_nr_sidelink:>8.1f}")
    print(f"    Satellite:    {sample.rsrp_satellite:>8.1f}")
    print(f"    MANET:        {sample.rsrp_manet:>8.1f}")
    print(f"\n  Throughputs (kbps):")
    print(f"    TETRA TMO:    {sample.throughput_tetra_tmo:>8.1f}")
    print(f"    LTE:          {sample.throughput_lte:>8.1f}")
    print(f"    5G:           {sample.throughput_5g:>8.1f}")
    print(f"\n  Latencies (ms):")
    print(f"    TETRA TMO:    {sample.latency_tetra_tmo:>8.1f}")
    print(f"    TETRA DMO:    {sample.latency_tetra_dmo:>8.1f}")
    print(f"    5G:           {sample.latency_5g:>8.1f}")
    print(f"    Satellite:    {sample.latency_satellite:>8.1f}")
    print(f"\n  Reliability (0-1):")
    print(f"    TETRA TMO:    {sample.reliability_tetra_tmo:>8.3f}")
    print(f"    TETRA DMO:    {sample.reliability_tetra_dmo:>8.3f}")
    print(f"    LTE:          {sample.reliability_lte:>8.3f}")
    print(f"    5G:           {sample.reliability_5g:>8.3f}")
    print(f"\n  Decision: Selected {sample.selected_rat} (reward: {sample.reward:.3f})")
    
    # Step 7: Show usage instructions
    print("\n[STEP 7] Usage Instructions")
    print("-" * 90)
    print("""
Loading the dataset in your code:

    from src.data.dataset_generator import DatasetManager
    
    manager = DatasetManager()
    
    # Load full dataset
    dataset = manager.load_dataset("sc_cmab_dataset_10k", format='csv')
    
    # Convert to pandas DataFrame for analysis
    df = manager.dataset_to_dataframe(dataset)
    
    # Get statistics
    stats = manager.get_dataset_statistics(dataset)
    
    # Access individual samples
    for sample in dataset:
        print(f"Selected RAT: {sample.selected_rat}")
        print(f"Reward: {sample.reward}")
        print(f"RSRP values: TETRA-TMO={sample.rsrp_tetra_tmo:.1f}, ...")

Dataset Features:
  • 10,000 realistic samples across 6 scenarios
  • All 7 RAT measurements per sample (RSRP, throughput, latency, reliability)
  • Context information (speed, location, battery, time)
  • Ground-truth selections and rewards for training
  • Reproducible generation with fixed random seed

Use Cases:
  1. Train ML models for RAT selection
  2. Evaluate SC-CMAB algorithm performance
  3. Test safety constraint implementations
  4. Analyze RAT selection patterns
  5. Benchmark contextual bandit algorithms
    """)
    
    print("\n" + "="*90)
    print("DATASET GENERATION COMPLETE")
    print("="*90 + "\n")


if __name__ == "__main__":
    main()
