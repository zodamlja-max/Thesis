"""Comprehensive dataset generation and management for SC-CMAB RAT selection.

This module provides utilities to create, manage, and analyze datasets of
real-world signal measurements and network conditions across all 7 RATs.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import pickle

logger = logging.getLogger(__name__)


@dataclass
class DataSample:
    """Single sample in the dataset.
    
    Attributes:
        timestamp: When measurement was taken
        scenario: Type of scenario (urban, rural, moving, etc.)
        user_speed_kmh: User velocity
        latitude: User location latitude
        longitude: User location longitude
        time_of_day: Hour of day (0-24)
        battery_level: Battery percentage
        congestion: Network congestion level
        
        # Signal measurements (one per RAT)
        rsrp_tetra_tmo: TETRA TMO RSRP (dBm)
        rsrp_tetra_dmo: TETRA DMO RSRP (dBm)
        rsrp_lte: LTE RSRP (dBm)
        rsrp_5g: 5G RSRP (dBm)
        rsrp_nr_sidelink: NR-SideLink RSRP (dBm)
        rsrp_satellite: Satellite RSRP (dBm)
        rsrp_manet: MANET RSRP (dBm)
        
        # Performance metrics (one per RAT)
        throughput_tetra_tmo: TETRA TMO throughput (kbps)
        throughput_tetra_dmo: TETRA DMO throughput (kbps)
        throughput_lte: LTE throughput (kbps)
        throughput_5g: 5G throughput (kbps)
        throughput_nr_sidelink: NR-SideLink throughput (kbps)
        throughput_satellite: Satellite throughput (kbps)
        throughput_manet: MANET throughput (kbps)
        
        # Latency measurements (ms)
        latency_tetra_tmo: TETRA TMO latency
        latency_tetra_dmo: TETRA DMO latency
        latency_lte: LTE latency
        latency_5g: 5G latency
        latency_nr_sidelink: NR-SideLink latency
        latency_satellite: Satellite latency
        latency_manet: MANET latency
        
        # Reliability metrics (0-1 packet delivery ratio)
        reliability_tetra_tmo: TETRA TMO reliability
        reliability_tetra_dmo: TETRA DMO reliability
        reliability_lte: LTE reliability
        reliability_5g: 5G reliability
        reliability_nr_sidelink: NR-SideLink reliability
        reliability_satellite: Satellite reliability
        reliability_manet: MANET reliability
        
        # Selected RAT and reward (for training)
        selected_rat: Which RAT was actually selected
        reward: Actual reward received
    """
    # Context features
    timestamp: str
    scenario: str
    user_speed_kmh: float
    latitude: float
    longitude: float
    time_of_day: float
    battery_level: float
    congestion: float
    
    # RSRP measurements (dBm)
    rsrp_tetra_tmo: float
    rsrp_tetra_dmo: float
    rsrp_lte: float
    rsrp_5g: float
    rsrp_nr_sidelink: float
    rsrp_satellite: float
    rsrp_manet: float
    
    # Throughput (kbps)
    throughput_tetra_tmo: float
    throughput_tetra_dmo: float
    throughput_lte: float
    throughput_5g: float
    throughput_nr_sidelink: float
    throughput_satellite: float
    throughput_manet: float
    
    # Latency (ms)
    latency_tetra_tmo: float
    latency_tetra_dmo: float
    latency_lte: float
    latency_5g: float
    latency_nr_sidelink: float
    latency_satellite: float
    latency_manet: float
    
    # Reliability (0-1)
    reliability_tetra_tmo: float
    reliability_tetra_dmo: float
    reliability_lte: float
    reliability_5g: float
    reliability_nr_sidelink: float
    reliability_satellite: float
    reliability_manet: float
    
    # Outcomes
    selected_rat: str
    reward: float


class DatasetGenerator:
    """Generates realistic datasets for SC-CMAB training and evaluation."""

    # RAT characteristics for realistic generation
    RAT_PROFILES = {
        'tetra_tmo': {
            'rsrp_mean': -75, 'rsrp_std': 8,
            'throughput_mean': 9.6, 'throughput_std': 2.0,
            'latency_mean': 65, 'latency_std': 15,
            'reliability_mean': 0.995, 'reliability_std': 0.005
        },
        'tetra_dmo': {
            'rsrp_mean': -70, 'rsrp_std': 12,
            'throughput_mean': 4.8, 'throughput_std': 1.5,
            'latency_mean': 35, 'latency_std': 10,
            'reliability_mean': 0.97, 'reliability_std': 0.03
        },
        'lte': {
            'rsrp_mean': -85, 'rsrp_std': 10,
            'throughput_mean': 50000, 'throughput_std': 15000,
            'latency_mean': 60, 'latency_std': 25,
            'reliability_mean': 0.985, 'reliability_std': 0.01
        },
        '5g': {
            'rsrp_mean': -95, 'rsrp_std': 12,
            'throughput_mean': 500000, 'throughput_std': 150000,
            'latency_mean': 5, 'latency_std': 3,
            'reliability_mean': 0.98, 'reliability_std': 0.015
        },
        'nr_sidelink': {
            'rsrp_mean': -80, 'rsrp_std': 10,
            'throughput_mean': 100000, 'throughput_std': 30000,
            'latency_mean': 25, 'latency_std': 12,
            'reliability_mean': 0.96, 'reliability_std': 0.04
        },
        'satellite': {
            'rsrp_mean': -135, 'rsrp_std': 5,
            'throughput_mean': 10000, 'throughput_std': 2000,
            'latency_mean': 600, 'latency_std': 80,
            'reliability_mean': 0.995, 'reliability_std': 0.003
        },
        'manet': {
            'rsrp_mean': -75, 'rsrp_std': 15,
            'throughput_mean': 20000, 'throughput_std': 8000,
            'latency_mean': 100, 'latency_std': 50,
            'reliability_mean': 0.88, 'reliability_std': 0.12
        }
    }

    # Scenarios and their characteristics
    SCENARIOS = {
        'urban_stationary': {
            'description': 'Stationary in urban area with good coverage',
            'speed_range': (0, 5),
            'lat_range': (48.0, 48.5),  # Example: Munich
            'lon_range': (11.4, 11.9),
            'signal_quality': 'good',
            'infrastructure_available': True,
            'weight': 0.25
        },
        'urban_mobile': {
            'description': 'Vehicle in urban area',
            'speed_range': (20, 60),
            'lat_range': (48.0, 48.5),
            'lon_range': (11.4, 11.9),
            'signal_quality': 'fair',
            'infrastructure_available': True,
            'weight': 0.20
        },
        'rural_stationary': {
            'description': 'Stationary in rural area',
            'speed_range': (0, 5),
            'lat_range': (47.5, 48.0),
            'lon_range': (11.0, 11.4),
            'signal_quality': 'fair',
            'infrastructure_available': False,
            'weight': 0.15
        },
        'rural_mobile': {
            'description': 'Vehicle in rural area',
            'speed_range': (40, 100),
            'lat_range': (47.5, 48.0),
            'lon_range': (11.0, 11.4),
            'signal_quality': 'poor',
            'infrastructure_available': False,
            'weight': 0.15
        },
        'tactical_team': {
            'description': 'Tactical team moving on foot',
            'speed_range': (0, 10),
            'lat_range': (47.0, 48.5),
            'lon_range': (11.0, 11.9),
            'signal_quality': 'poor',
            'infrastructure_available': False,
            'weight': 0.15
        },
        'highway_high_speed': {
            'description': 'Vehicle on highway',
            'speed_range': (100, 150),
            'lat_range': (47.5, 48.5),
            'lon_range': (11.0, 11.9),
            'signal_quality': 'fair',
            'infrastructure_available': True,
            'weight': 0.10
        }
    }

    def __init__(self, random_seed: int = 42):
        """Initialize dataset generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        logger.info(f"DatasetGenerator initialized (seed={random_seed})")

    def generate_dataset(
        self,
        num_samples: int = 10000,
        scenarios: Optional[List[str]] = None
    ) -> List[DataSample]:
        """Generate a complete dataset with realistic samples.
        
        Args:
            num_samples: Number of samples to generate
            scenarios: List of scenarios to include (None = all)
            
        Returns:
            List of DataSample objects
        """
        if scenarios is None:
            scenarios = list(self.SCENARIOS.keys())
        
        dataset = []
        
        for i in range(num_samples):
            # Select scenario based on weights
            scenario_weights = [
                self.SCENARIOS[s]['weight'] for s in scenarios
            ]
            scenario_weights = np.array(scenario_weights) / sum(scenario_weights)
            selected_scenario = np.random.choice(scenarios, p=scenario_weights)
            
            sample = self._generate_sample(selected_scenario, i)
            dataset.append(sample)
            
            if (i + 1) % 1000 == 0:
                logger.info(f"Generated {i + 1}/{num_samples} samples")
        
        logger.info(f"Generated dataset with {num_samples} samples")
        return dataset

    def _generate_sample(self, scenario: str, sample_id: int) -> DataSample:
        """Generate a single data sample.
        
        Args:
            scenario: Scenario type
            sample_id: Sample ID for reproducibility
            
        Returns:
            DataSample object
        """
        scenario_config = self.SCENARIOS[scenario]
        
        # Generate context features
        timestamp = datetime.now() - timedelta(hours=sample_id % 168)  # Last week
        user_speed = np.random.uniform(*scenario_config['speed_range'])
        latitude = np.random.uniform(*scenario_config['lat_range'])
        longitude = np.random.uniform(*scenario_config['lon_range'])
        time_of_day = (timestamp.hour + np.random.normal(0, 0.5)) % 24
        battery_level = np.random.uniform(20, 100)
        congestion = np.random.uniform(0, 500)
        
        # Generate signal measurements based on scenario
        rsrp_values = self._generate_rsrp_values(scenario)
        throughput_values = self._generate_throughput_values(rsrp_values, scenario)
        latency_values = self._generate_latency_values(rsrp_values, scenario)
        reliability_values = self._generate_reliability_values(rsrp_values, scenario)
        
        # Simulate RAT selection and reward
        selected_rat, reward = self._simulate_selection(
            rsrp_values, throughput_values, latency_values,
            reliability_values, user_speed, battery_level
        )
        
        return DataSample(
            timestamp=timestamp.isoformat(),
            scenario=scenario,
            user_speed_kmh=user_speed,
            latitude=latitude,
            longitude=longitude,
            time_of_day=time_of_day,
            battery_level=battery_level,
            congestion=congestion,
            # RSRP
            rsrp_tetra_tmo=rsrp_values['tetra_tmo'],
            rsrp_tetra_dmo=rsrp_values['tetra_dmo'],
            rsrp_lte=rsrp_values['lte'],
            rsrp_5g=rsrp_values['5g'],
            rsrp_nr_sidelink=rsrp_values['nr_sidelink'],
            rsrp_satellite=rsrp_values['satellite'],
            rsrp_manet=rsrp_values['manet'],
            # Throughput
            throughput_tetra_tmo=throughput_values['tetra_tmo'],
            throughput_tetra_dmo=throughput_values['tetra_dmo'],
            throughput_lte=throughput_values['lte'],
            throughput_5g=throughput_values['5g'],
            throughput_nr_sidelink=throughput_values['nr_sidelink'],
            throughput_satellite=throughput_values['satellite'],
            throughput_manet=throughput_values['manet'],
            # Latency
            latency_tetra_tmo=latency_values['tetra_tmo'],
            latency_tetra_dmo=latency_values['tetra_dmo'],
            latency_lte=latency_values['lte'],
            latency_5g=latency_values['5g'],
            latency_nr_sidelink=latency_values['nr_sidelink'],
            latency_satellite=latency_values['satellite'],
            latency_manet=latency_values['manet'],
            # Reliability
            reliability_tetra_tmo=reliability_values['tetra_tmo'],
            reliability_tetra_dmo=reliability_values['tetra_dmo'],
            reliability_lte=reliability_values['lte'],
            reliability_5g=reliability_values['5g'],
            reliability_nr_sidelink=reliability_values['nr_sidelink'],
            reliability_satellite=reliability_values['satellite'],
            reliability_manet=reliability_values['manet'],
            # Outcomes
            selected_rat=selected_rat,
            reward=reward
        )

    def _generate_rsrp_values(self, scenario: str) -> Dict[str, float]:
        """Generate RSRP values based on scenario."""
        scenario_config = self.SCENARIOS[scenario]
        rsrp_values = {}
        
        if scenario_config['signal_quality'] == 'good':
            signal_adjustment = 10  # Better signal
        elif scenario_config['signal_quality'] == 'fair':
            signal_adjustment = 0
        else:  # poor
            signal_adjustment = -15
        
        for rat, profile in self.RAT_PROFILES.items():
            mean = profile['rsrp_mean'] + signal_adjustment
            std = profile['rsrp_std']
            rsrp = np.random.normal(mean, std)
            rsrp = np.clip(rsrp, mean - 30, mean + 10)  # Realistic bounds
            rsrp_values[rat] = float(rsrp)
        
        return rsrp_values

    def _generate_throughput_values(
        self,
        rsrp_values: Dict[str, float],
        scenario: str
    ) -> Dict[str, float]:
        """Generate throughput values based on RSRP."""
        throughput_values = {}
        
        for rat, profile in self.RAT_PROFILES.items():
            base_throughput = profile['throughput_mean']
            
            # Throughput degrades with poor signal
            rsrp = rsrp_values[rat]
            rsrp_reference = profile['rsrp_mean']
            rsrp_factor = np.clip((rsrp - (rsrp_reference - 30)) / 30, 0.1, 1.0)
            
            # Add noise
            noise = np.random.normal(0, profile['throughput_std'])
            throughput = base_throughput * rsrp_factor + noise
            throughput = max(0, throughput)
            
            throughput_values[rat] = float(throughput)
        
        return throughput_values

    def _generate_latency_values(
        self,
        rsrp_values: Dict[str, float],
        scenario: str
    ) -> Dict[str, float]:
        """Generate latency values based on scenario and RSRP."""
        latency_values = {}
        
        # Higher mobility = higher latency variability
        scenario_config = self.SCENARIOS[scenario]
        speed = np.mean(scenario_config['speed_range'])
        speed_factor = 1 + (speed / 100) * 0.5  # Up to 1.5x increase at high speed
        
        for rat, profile in self.RAT_PROFILES.items():
            base_latency = profile['latency_mean'] * speed_factor
            noise = np.random.normal(0, profile['latency_std'])
            latency = base_latency + noise
            latency = max(1, latency)  # At least 1ms
            
            latency_values[rat] = float(latency)
        
        return latency_values

    def _generate_reliability_values(
        self,
        rsrp_values: Dict[str, float],
        scenario: str
    ) -> Dict[str, float]:
        """Generate reliability values based on RSRP and scenario."""
        reliability_values = {}
        scenario_config = self.SCENARIOS[scenario]
        
        for rat, profile in self.RAT_PROFILES.items():
            base_reliability = profile['reliability_mean']
            
            # Reliability degrades with poor signal
            rsrp = rsrp_values[rat]
            rsrp_reference = profile['rsrp_mean']
            signal_penalty = max(0, (rsrp_reference - rsrp) / 50) * 0.2  # Up to 20% penalty
            
            # Ad-hoc RATs degrade in poor scenarios
            if rat in ['tetra_dmo', 'nr_sidelink', 'manet']:
                if scenario_config['infrastructure_available']:
                    scenario_bonus = 0.05  # Slightly better in good scenarios
                else:
                    scenario_bonus = -0.1  # Worse when no infrastructure
            else:
                scenario_bonus = 0
            
            reliability = base_reliability - signal_penalty + scenario_bonus
            reliability = np.clip(reliability, 0.5, 0.999)
            
            reliability_values[rat] = float(reliability)
        
        return reliability_values

    def _simulate_selection(
        self,
        rsrp_values: Dict[str, float],
        throughput_values: Dict[str, float],
        latency_values: Dict[str, float],
        reliability_values: Dict[str, float],
        user_speed: float,
        battery_level: float
    ) -> Tuple[str, float]:
        """Simulate intelligent RAT selection.
        
        Returns:
            Tuple of (selected RAT name, reward value)
        """
        scores = {}
        
        # Score each RAT
        for rat in self.RAT_PROFILES.keys():
            # Normalize metrics to [0, 1]
            rsrp_norm = max(0, (rsrp_values[rat] + 140) / 140)  # -140 to 0 dBm
            tput_norm = min(1, throughput_values[rat] / 500000)  # Normalize to 500 Mbps
            lat_norm = max(0, 1 - latency_values[rat] / 1000)  # Normalize to 1s
            rel_norm = reliability_values[rat]
            
            # Weighted score (context-dependent)
            if user_speed > 100:  # High speed: prioritize reliability
                score = 0.2 * rsrp_norm + 0.1 * tput_norm + 0.3 * lat_norm + 0.4 * rel_norm
            elif battery_level < 30:  # Low battery: prioritize efficiency
                score = 0.3 * rsrp_norm + 0.2 * tput_norm + 0.2 * lat_norm + 0.3 * rel_norm
            else:  # Normal: balanced
                score = 0.25 * rsrp_norm + 0.25 * tput_norm + 0.25 * lat_norm + 0.25 * rel_norm
            
            scores[rat] = score
        
        selected_rat = max(scores.keys(), key=lambda k: scores[k])
        reward = float(scores[selected_rat])
        
        return selected_rat, reward


class DatasetManager:
    """Manages dataset persistence and operations."""

    def __init__(self, data_dir: str = "data"):
        """Initialize dataset manager.
        
        Args:
            data_dir: Directory to store datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        logger.info(f"DatasetManager initialized (dir={data_dir})")

    def save_dataset(
        self,
        dataset: List[DataSample],
        name: str,
        format: str = 'csv'
    ):
        """Save dataset to disk.
        
        Args:
            dataset: List of DataSample objects
            name: Dataset name (without extension)
            format: Format to save ('csv', 'json', or 'pickle')
        """
        output_path = self.data_dir / f"{name}.{format}"
        
        if format == 'csv':
            df = pd.DataFrame([asdict(sample) for sample in dataset])
            df.to_csv(output_path, index=False)
            logger.info(f"Saved CSV dataset: {output_path}")
        
        elif format == 'json':
            data = [asdict(sample) for sample in dataset]
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info(f"Saved JSON dataset: {output_path}")
        
        elif format == 'pickle':
            with open(output_path, 'wb') as f:
                pickle.dump(dataset, f)
            logger.info(f"Saved Pickle dataset: {output_path}")

    def load_dataset(
        self,
        name: str,
        format: str = 'csv'
    ) -> List[DataSample]:
        """Load dataset from disk.
        
        Args:
            name: Dataset name (without extension)
            format: Format to load from
            
        Returns:
            List of DataSample objects
        """
        input_path = self.data_dir / f"{name}.{format}"
        
        if format == 'csv':
            df = pd.read_csv(input_path)
            dataset = [DataSample(**row.to_dict()) for _, row in df.iterrows()]
            logger.info(f"Loaded CSV dataset: {input_path}")
        
        elif format == 'json':
            with open(input_path, 'r') as f:
                data = json.load(f)
            dataset = [DataSample(**item) for item in data]
            logger.info(f"Loaded JSON dataset: {input_path}")
        
        elif format == 'pickle':
            with open(input_path, 'rb') as f:
                dataset = pickle.load(f)
            logger.info(f"Loaded Pickle dataset: {input_path}")
        
        return dataset

    def dataset_to_dataframe(self, dataset: List[DataSample]) -> pd.DataFrame:
        """Convert dataset to pandas DataFrame for analysis.
        
        Args:
            dataset: List of DataSample objects
            
        Returns:
            Pandas DataFrame
        """
        return pd.DataFrame([asdict(sample) for sample in dataset])

    def get_dataset_statistics(self, dataset: List[DataSample]) -> Dict:
        """Get statistics about dataset.
        
        Args:
            dataset: List of DataSample objects
            
        Returns:
            Dictionary with statistics
        """
        df = self.dataset_to_dataframe(dataset)
        
        stats = {
            'total_samples': len(dataset),
            'scenarios': df['scenario'].value_counts().to_dict(),
            'speed_mean': float(df['user_speed_kmh'].mean()),
            'speed_std': float(df['user_speed_kmh'].std()),
            'battery_mean': float(df['battery_level'].mean()),
            'selected_rats': df['selected_rat'].value_counts().to_dict(),
            'reward_mean': float(df['reward'].mean()),
            'reward_std': float(df['reward'].std()),
        }
        
        # Add RSRP statistics
        rsrp_cols = [col for col in df.columns if col.startswith('rsrp_')]
        rsrp_stats = {}
        for col in rsrp_cols:
            rat_name = col.replace('rsrp_', '')
            rsrp_stats[rat_name] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max())
            }
        stats['rsrp_statistics'] = rsrp_stats
        
        return stats

    def print_dataset_summary(self, dataset: List[DataSample]):
        """Print summary statistics of dataset."""
        stats = self.get_dataset_statistics(dataset)
        df = self.dataset_to_dataframe(dataset)
        
        print("\n" + "="*90)
        print("DATASET SUMMARY")
        print("="*90)
        print(f"\nTotal Samples: {stats['total_samples']}")
        
        print(f"\nScenario Distribution:")
        for scenario, count in stats['scenarios'].items():
            percentage = (count / stats['total_samples']) * 100
            print(f"  {scenario:<25} {count:>6} ({percentage:>5.1f}%)")
        
        print(f"\nUser Speed Statistics:")
        print(f"  Mean: {stats['speed_mean']:>8.2f} km/h")
        print(f"  Std Dev: {stats['speed_std']:>8.2f} km/h")
        
        print(f"\nBattery Level:")
        print(f"  Mean: {stats['battery_mean']:>8.2f}%")
        
        print(f"\nSelected RAT Distribution:")
        for rat, count in stats['selected_rats'].items():
            percentage = (count / stats['total_samples']) * 100
            print(f"  {rat:<20} {count:>6} ({percentage:>5.1f}%)")
        
        print(f"\nReward Statistics:")
        print(f"  Mean: {stats['reward_mean']:>8.3f}")
        print(f"  Std Dev: {stats['reward_std']:>8.3f}")
        
        print(f"\nRSRP Statistics by RAT:")
        for rat, rsrp_stat in stats['rsrp_statistics'].items():
            print(f"\n  {rat.upper()}:")
            print(f"    Mean: {rsrp_stat['mean']:>8.2f} dBm")
            print(f"    Std:  {rsrp_stat['std']:>8.2f} dBm")
            print(f"    Range: {rsrp_stat['min']:>8.2f} to {rsrp_stat['max']:>8.2f} dBm")
        
        print("\n" + "="*90 + "\n")
