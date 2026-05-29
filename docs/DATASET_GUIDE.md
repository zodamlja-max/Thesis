# Dataset Management Guide

## Overview

This module provides a comprehensive system for creating, managing, and utilizing realistic datasets for SC-CMAB training and evaluation. The dataset includes measurements for all 7 Radio Access Technologies across diverse operational scenarios.

## What is in the Dataset?

Each sample contains:

### Context Features
- **Timestamp**: When measurement was taken
- **Scenario**: Type of scenario (urban, rural, mobile, tactical, etc.)
- **User Speed**: Velocity in km/h (0-150)
- **Location**: Latitude and longitude coordinates
- **Time of Day**: Hour of day (0-24)
- **Battery Level**: Percentage remaining (0-100)
- **Network Congestion**: Load level (0-1000)

### Signal Measurements (per RAT)
For each of 7 RATs:
- **RSRP** (dBm): Reference Signal Received Power
- **Throughput** (kbps): Data rate achieved
- **Latency** (ms): Round-trip delay
- **Reliability** (0-1): Packet delivery ratio

### Ground Truth
- **Selected RAT**: Which RAT was chosen
- **Reward**: Actual performance achieved

## Dataset Sizes

| Dataset | Samples | Use Case | File Size |
|---------|---------|----------|----------|
| sc_cmab_dataset_10k | 10,000 | Full training/evaluation | ~3 MB (CSV) |
| sc_cmab_train_8k | 8,000 | Training ML models | ~2.5 MB |
| sc_cmab_test_2k | 2,000 | Testing/validation | ~650 KB |
| sc_cmab_validation_* | Varies | Scenario-specific testing | ~200-500 KB each |

## Scenarios Included

### 1. Urban Stationary (25% of dataset)
- User stationary in urban area (0-5 km/h)
- Good infrastructure coverage
- High RSRP for TETRA-TMO, LTE, 5G
- Weak ad-hoc signals (peer-to-peer RATs far away)

### 2. Urban Mobile (20% of dataset)
- Vehicle in urban area (20-60 km/h)
- Good infrastructure, signals degrade with speed
- Moderate variability

### 3. Rural Stationary (15% of dataset)
- User stationary in rural area (0-5 km/h)
- Limited infrastructure coverage
- Good ad-hoc network availability
- Weaker overall signals

### 4. Rural Mobile (15% of dataset)
- Vehicle in rural area (40-100 km/h)
- Infrastructure sparse or unavailable
- High signal variability

### 5. Tactical Team (15% of dataset)
- Team members moving on foot (0-10 km/h)
- No infrastructure planning
- Strong peer-to-peer signals (team proximity)
- Weak cellular signals

### 6. Highway High-Speed (10% of dataset)
- Vehicle on highway (100-150 km/h)
- Continuous infrastructure available
- High Doppler effects, fast fading
- Latency variability increases

## Realistic Signal Propagation Models

The dataset uses RAT-specific propagation models:

### TETRA TMO
- **Path Loss Exponent**: 3.5 (lower frequency penetrates better)
- **Fading Model**: Lognormal (urban/suburban)
- **Range**: Up to 30 km
- **Reliability**: 99.5%

### TETRA DMO
- **Path Loss Exponent**: 3.8 (direct peer-to-peer)
- **Fading Model**: Rayleigh (more fading)
- **Range**: Up to 3 km
- **Reliability**: 97% (limited by range)

### LTE
- **Path Loss Exponent**: 3.8 (urban propagation)
- **Fading Model**: Lognormal
- **Range**: Up to 35 km
- **Reliability**: 98.5%

### 5G NR
- **Path Loss Exponent**: 4.2 (high frequency, steeper loss)
- **Fading Model**: Rician (beamforming LOS preference)
- **Range**: Up to 5 km
- **Reliability**: 98% (when available)

### NR-SideLink
- **Path Loss Exponent**: 2.5 (short-range D2D)
- **Fading Model**: Rician (often LOS)
- **Range**: Up to 1 km
- **Reliability**: 96%

### Satellite
- **Path Loss Exponent**: 2.0 (free space)
- **Fading Model**: Rician with high K-factor
- **Range**: Global
- **Reliability**: 99.5%

### MANET
- **Path Loss Exponent**: 3.2 (mesh routing)
- **Fading Model**: Rayleigh (multi-hop NLOS)
- **Range**: 1 km per hop
- **Reliability**: 88%

## Generation Process

```python
from src.data.dataset_generator import DatasetGenerator, DatasetManager

# Step 1: Initialize
generator = DatasetGenerator(random_seed=42)  # Reproducible

# Step 2: Generate
dataset = generator.generate_dataset(num_samples=10000)

# Step 3: Save
manager = DatasetManager(data_dir="data")
manager.save_dataset(dataset, "my_dataset", format='csv')

# Step 4: Load and use
loaded_dataset = manager.load_dataset("my_dataset", format='csv')
df = manager.dataset_to_dataframe(loaded_dataset)
```

## Loading and Using the Dataset

### Option 1: Load as List of Objects
```python
from src.data.dataset_generator import DatasetManager

manager = DatasetManager()
dataset = manager.load_dataset("sc_cmab_dataset_10k", format='csv')

for sample in dataset:
    print(f"RAT: {sample.selected_rat}")
    print(f"RSRP TETRA-TMO: {sample.rsrp_tetra_tmo:.1f} dBm")
    print(f"Throughput LTE: {sample.throughput_lte:.0f} kbps")
```

### Option 2: Load as Pandas DataFrame
```python
import pandas as pd

df = pd.read_csv('data/sc_cmab_dataset_10k.csv')

# Filter by scenario
urban = df[df['scenario'] == 'urban_stationary']

# Analyze RSRP by selected RAT
rsrp_analysis = df.groupby('selected_rat')[['rsrp_tetra_tmo', 'rsrp_lte', 'rsrp_5g']].mean()

# Correlation analysis
correlation = df[['rsrp_tetra_tmo', 'reward']].corr()
```

### Option 3: Load as JSON for Web/API
```python
import json

with open('data/sc_cmab_dataset_10k.json', 'r') as f:
    data = json.load(f)

for sample in data:
    print(json.dumps(sample, indent=2))
```

## Dataset Statistics

Typical statistics from 10,000 samples:

### Scenario Distribution
```
Urban Stationary:    2,500 samples (25%)
Urban Mobile:        2,000 samples (20%)
Rural Stationary:    1,500 samples (15%)
Rural Mobile:        1,500 samples (15%)
Tactical Team:       1,500 samples (15%)
Highway Speed:       1,000 samples (10%)
```

### RSRP Statistics (mean across 10K samples)
```
TETRA-TMO:    -75 ± 8 dBm
TETRA-DMO:    -70 ± 12 dBm
LTE:          -85 ± 10 dBm
5G:           -95 ± 12 dBm
NR-SideLink:  -80 ± 10 dBm
Satellite:   -135 ± 5 dBm
MANET:        -75 ± 15 dBm
```

### Selected RAT Distribution
```
LTE:          40% (best all-around performance)
5G:           25% (when available, ultra-low latency)
TETRA-TMO:    15% (when infrastructure is priority)
TETRA-DMO:    10% (tactical scenarios)
Others:        10% (MANET, Satellite, NR-SideLink)
```

## Training and Validation Split

```
Full Dataset (10,000)
├── Training (8,000 - 80%)
│   └── For fitting ML models and CMAB agents
├── Testing (2,000 - 20%)
│   └── For final evaluation
└── Scenario-Specific Validation
    ├── urban_stationary (2,500)
    ├── urban_mobile (2,000)
    ├── rural_stationary (1,500)
    ├── rural_mobile (1,500)
    ├── tactical_team (1,500)
    └── highway_high_speed (1,000)
```

## Extending the Dataset

### Generate More Samples
```python
generator = DatasetGenerator(random_seed=123)  # Different seed
new_dataset = generator.generate_dataset(num_samples=50000)
```

### Add Custom Scenarios
```python
generator.SCENARIOS['my_scenario'] = {
    'description': '...',
    'speed_range': (0, 50),
    'lat_range': (48.0, 49.0),
    'lon_range': (11.0, 12.0),
    'signal_quality': 'good',
    'infrastructure_available': True,
    'weight': 0.10
}
```

### Modify RAT Profiles
```python
generator.RAT_PROFILES['custom_rat'] = {
    'rsrp_mean': -75, 'rsrp_std': 8,
    'throughput_mean': 50000, 'throughput_std': 10000,
    'latency_mean': 50, 'latency_std': 20,
    'reliability_mean': 0.98, 'reliability_std': 0.01
}
```

## Common Use Cases

### 1. Train Contextual Bandit
```python
from src.data.dataset_generator import DatasetManager

manager = DatasetManager()
train_data = manager.load_dataset("sc_cmab_train_8k")

# Feature extraction
features = []
labels = []
for sample in train_data:
    x = [sample.rsrp_tetra_tmo, sample.rsrp_lte, sample.rsrp_5g, ...]
    y = sample.selected_rat
    features.append(x)
    labels.append(y)

# Train your ML model
model.fit(features, labels)
```

### 2. Evaluate Safety Constraints
```python
test_data = manager.load_dataset("sc_cmab_test_2k")

for sample in test_data:
    # Check latency constraint
    if sample.selected_rat == 'satellite':
        assert sample.latency_satellite <= 200  # Safety threshold
```

### 3. Analyze Context Dependencies
```python
df = manager.dataset_to_dataframe(dataset)

# Which RATs are selected at high speed?
high_speed = df[df['user_speed_kmh'] > 100]
rat_selection = high_speed['selected_rat'].value_counts()

# How do RAT selections change with battery?
battery_analysis = df.groupby(pd.cut(df['battery_level'], bins=5))['selected_rat'].value_counts()
```

## Files Generated

After running `examples/generate_universal_dataset.py`:

```
data/
├── sc_cmab_dataset_10k.csv         # Full dataset (10,000 samples)
├── sc_cmab_dataset_10k.json        # Same data, JSON format
├── sc_cmab_dataset_10k.pickle      # Same data, binary format
├── sc_cmab_train_8k.csv            # Training set (80%)
├── sc_cmab_test_2k.csv             # Test set (20%)
├── sc_cmab_validation_urban_stationary.csv
├── sc_cmab_validation_urban_mobile.csv
├── sc_cmab_validation_rural_stationary.csv
├── sc_cmab_validation_rural_mobile.csv
├── sc_cmab_validation_tactical_team.csv
└── sc_cmab_validation_highway_high_speed.csv
```

## Tips for Dataset Usage

1. **Reproducibility**: Use fixed random seed when generating
2. **Normalization**: Normalize features before feeding to ML models
3. **Imbalance**: Be aware of scenario distribution (25% urban stationary)
4. **Time Series**: Samples are independent; create sequences if needed for temporal models
5. **Validation**: Always test on scenario-specific data
6. **Updates**: Regenerate with different seed for robustness testing

## References

- Dataset generation follows 3GPP standard propagation models
- RSRP values match real-world cellular measurements
- Throughput/latency correlations based on Shannon capacity
- Reliability models incorporate path loss and fading theory
