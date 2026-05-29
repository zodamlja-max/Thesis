"""Context-dependent signal strength monitoring for decision-making.

This module integrates signal strength measurements into the context vector,
allowing the SC-CMAB algorithm to make RAT selection decisions based on
real-time signal quality observations.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

from src.core.signal_strength import MultiRATSignalSimulator, RATType, SignalStrengthModels
from src.core.context_vector import RawContextMeasurements

logger = logging.getLogger(__name__)


@dataclass
class SignalMeasurementRecord:
    """Record of signal measurement for a specific RAT.
    
    Attributes:
        timestamp: When measurement was taken
        rsrp_dbm: RSRP value in dBm
        distance_m: Estimated distance to transmitter
        los_condition: Whether LOS condition detected
        quality_score: Normalized quality 0-1
    """
    timestamp: datetime
    rsrp_dbm: float
    distance_m: float
    los_condition: bool
    quality_score: float


class SignalMonitor:
    """Monitors and tracks signal strength for all RATs over time.
    
    This class maintains history of signal measurements and provides
    analysis methods for the SC-CMAB decision engine.
    """

    def __init__(self, window_size: int = 10):
        """Initialize signal monitor.
        
        Args:
            window_size: Number of recent measurements to maintain
        """
        self.simulator = MultiRATSignalSimulator()
        self.window_size = window_size
        self.measurement_history: Dict[RATType, List[SignalMeasurementRecord]] = {
            rat_type: [] for rat_type in RATType
        }
        self.accessible_rats: Dict[RATType, bool] = {
            rat_type: False for rat_type in RATType
        }
        logger.info(f"SignalMonitor initialized (window_size={window_size})")

    def update_signal_measurements(
        self,
        distances_m: Dict[RATType, float],
        los_conditions: Optional[Dict[RATType, bool]] = None
    ) -> Dict[RATType, float]:
        """Update signal measurements for all RATs.
        
        Args:
            distances_m: Distance to each RAT transmitter
            los_conditions: Optional LOS conditions
            
        Returns:
            Current RSRP measurements for all RATs
        """
        measurements = self.simulator.measure_all_rats(distances_m, los_conditions)
        timestamp = datetime.now()
        
        # Record measurements
        for rat_type, rsrp in measurements.items():
            distance = distances_m.get(rat_type, float('inf'))
            los = los_conditions.get(rat_type, False) if los_conditions else False
            quality = self.simulator.get_rat_signal_quality(rat_type)
            
            record = SignalMeasurementRecord(
                timestamp=timestamp,
                rsrp_dbm=rsrp,
                distance_m=distance,
                los_condition=los,
                quality_score=quality
            )
            
            # Keep only recent measurements
            self.measurement_history[rat_type].append(record)
            if len(self.measurement_history[rat_type]) > self.window_size:
                self.measurement_history[rat_type].pop(0)
            
            # Update accessibility: RAT is accessible if signal is good enough
            self._update_accessibility(rat_type, rsrp)
        
        return measurements

    def _update_accessibility(self, rat_type: RATType, rsrp_dbm: float):
        """Update accessibility status based on signal strength.
        
        Args:
            rat_type: Type of RAT
            rsrp_dbm: Current RSRP measurement
        """
        model = self.simulator.models[rat_type]
        config = model.config
        
        # RAT is accessible if signal is above minimum threshold
        # Use a margin (typically -5 to -10 dBm) above absolute minimum
        accessibility_threshold = config.rsrp_min_dbm + 5.0
        self.accessible_rats[rat_type] = rsrp_dbm >= accessibility_threshold

    def get_accessible_rats(self) -> List[RATType]:
        """Get list of currently accessible RATs.
        
        Returns:
            List of RAT types with sufficient signal strength
        """
        return [rat_type for rat_type, accessible in self.accessible_rats.items()
                if accessible]

    def get_rsrp_vector(self) -> np.ndarray:
        """Get current RSRP values as normalized vector.
        
        Returns:
            Vector of normalized RSRP values [-1, 1] for all RATs
        """
        rsrp_vector = np.zeros(len(RATType))
        
        for idx, rat_type in enumerate(RATType):
            if self.measurement_history[rat_type]:
                latest = self.measurement_history[rat_type][-1]
                model = self.simulator.models[rat_type]
                config = model.config
                
                # Normalize to [-1, 1]
                rsrp_normalized = -1 + 2 * (
                    (latest.rsrp_dbm - config.rsrp_min_dbm) /
                    (config.rsrp_max_dbm - config.rsrp_min_dbm)
                )
                rsrp_vector[idx] = np.clip(rsrp_normalized, -1.0, 1.0)
        
        return rsrp_vector

    def get_signal_statistics(self, rat_type: RATType) -> Dict:
        """Get signal statistics for a specific RAT.
        
        Args:
            rat_type: Type of RAT
            
        Returns:
            Dictionary with signal statistics
        """
        history = self.measurement_history[rat_type]
        if not history:
            return {'available': False, 'measurements': 0}
        
        rsrp_values = [record.rsrp_dbm for record in history]
        quality_values = [record.quality_score for record in history]
        
        return {
            'available': True,
            'measurements': len(history),
            'latest_rsrp': rsrp_values[-1],
            'mean_rsrp': float(np.mean(rsrp_values)),
            'std_rsrp': float(np.std(rsrp_values)),
            'min_rsrp': float(np.min(rsrp_values)),
            'max_rsrp': float(np.max(rsrp_values)),
            'mean_quality': float(np.mean(quality_values)),
            'trend': self._calculate_trend(rsrp_values)
        }

    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend in signal measurements.
        
        Args:
            values: List of recent measurements
            
        Returns:
            'improving', 'degrading', or 'stable'
        """
        if len(values) < 3:
            return 'stable'
        
        recent_mean = np.mean(values[-3:])
        older_mean = np.mean(values[:-3])
        
        diff = recent_mean - older_mean
        if diff > 2.0:  # 2 dB improvement
            return 'improving'
        elif diff < -2.0:  # 2 dB degradation
            return 'degrading'
        else:
            return 'stable'

    def get_best_rat_by_signal(self) -> Tuple[Optional[RATType], float]:
        """Get RAT with best current signal strength.
        
        Returns:
            Tuple of (best RAT type, RSRP value)
        """
        best_rat = None
        best_rsrp = float('-inf')
        
        for rat_type in RATType:
            history = self.measurement_history[rat_type]
            if history:
                latest_rsrp = history[-1].rsrp_dbm
                if latest_rsrp > best_rsrp:
                    best_rsrp = latest_rsrp
                    best_rat = rat_type
        
        return (best_rat, best_rsrp) if best_rat else (None, float('-inf'))

    def get_rat_ranking_by_signal(self) -> List[Tuple[RATType, float]]:
        """Get all RATs ranked by signal strength.
        
        Returns:
            List of (RAT type, RSRP value) tuples sorted by RSRP (best first)
        """
        rankings = []
        for rat_type in RATType:
            history = self.measurement_history[rat_type]
            if history:
                latest_rsrp = history[-1].rsrp_dbm
                rankings.append((rat_type, latest_rsrp))
        
        # Sort by RSRP descending (best first)
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings

    def print_signal_summary(self):
        """Print summary of current signal conditions."""
        print("\n" + "="*90)
        print("SIGNAL STRENGTH SUMMARY FOR CMAB DECISION")
        print("="*90)
        
        ranking = self.get_rat_ranking_by_signal()
        print("\nRAT Ranking by Signal Strength:")
        print("-" * 90)
        print(f"{'Rank':<6} {'RAT':<20} {'RSRP (dBm)':<15} {'Quality':<12} {'Accessible':<12}")
        print("-" * 90)
        
        for rank, (rat_type, rsrp) in enumerate(ranking, 1):
            stats = self.get_signal_statistics(rat_type)
            quality = stats.get('mean_quality', 0)
            accessible = self.accessible_rats[rat_type]
            
            print(f"{rank:<6} {rat_type.value:<20} {rsrp:>10.1f} dBm    "
                  f"{quality:>9.1%}     {str(accessible):<12}")
        
        print("\n" + "="*90)
        print("\nDetailed Statistics:")
        for rat_type in RATType:
            stats = self.get_signal_statistics(rat_type)
            if stats['available']:
                print(f"\n{rat_type.value}:")
                print(f"  Latest RSRP:   {stats['latest_rsrp']:>8.1f} dBm")
                print(f"  Mean RSRP:     {stats['mean_rsrp']:>8.1f} dBm")
                print(f"  Std Dev:       {stats['std_rsrp']:>8.1f} dBm")
                print(f"  Range:         {stats['min_rsrp']:>8.1f} to {stats['max_rsrp']:>8.1f} dBm")
                print(f"  Mean Quality:  {stats['mean_quality']:>8.1%}")
                print(f"  Trend:         {stats['trend']}")
                print(f"  Accessible:    {self.accessible_rats[rat_type]}")


def create_context_with_signals(
    monitor: SignalMonitor,
    user_speed_kmh: float,
    user_location: Tuple[float, float],
    time_of_day: float,
    battery_level: float,
    congestion_level: float
) -> RawContextMeasurements:
    """Create context measurements including signal strengths from monitor.
    
    Args:
        monitor: SignalMonitor instance with current measurements
        user_speed_kmh: User velocity in km/h
        user_location: Tuple of (latitude, longitude)
        time_of_day: Current time in hours (0-24)
        battery_level: Battery percentage (0-100)
        congestion_level: Network congestion (0-1000)
        
    Returns:
        RawContextMeasurements object for use by ContextVector
    """
    # Get RSRP values from monitor
    rsrp_values = {}
    for rat_type in RATType:
        history = monitor.measurement_history[rat_type]
        if history:
            rsrp_values[rat_type.value] = history[-1].rsrp_dbm
        else:
            rsrp_values[rat_type.value] = -150.0  # No signal
    
    # Create recent latency history (placeholder for now)
    latency_history = np.array([50.0, 55.0, 52.0, 48.0, 51.0])
    
    return RawContextMeasurements(
        user_speed=user_speed_kmh,
        rsrp_values=rsrp_values,
        interference_level=congestion_level,
        congestion=congestion_level,
        user_latitude=user_location[0],
        user_longitude=user_location[1],
        time_of_day=time_of_day,
        battery_level=battery_level,
        latency_history=latency_history,
        timestamp=datetime.now()
    )
