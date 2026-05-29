"""Context vector definition and operations for SC-CMAB.

This module defines the context vector x_t that captures the environment state
for the Radio Access Technology (RAT) selection problem.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class RawContextMeasurements:
    """Raw measurements from the environment before normalization."""
    user_speed: float  # km/h
    rsrp_values: Dict[str, float]  # dBm per RAT
    interference_level: float  # Watts or normalized
    congestion: float  # number of active users or percentage
    user_latitude: float  # degrees
    user_longitude: float  # degrees
    time_of_day: float  # hours (0-24)
    battery_level: float  # percentage (0-100)
    latency_history: np.ndarray  # recent latency measurements (ms)
    timestamp: datetime


class ContextVector:
    """Context vector x_t ∈ R^d for SC-CMAB RAT selection.
    
    The context vector encodes the environment state that influences optimal
    RAT selection. All components are normalized to [0, 1] or [-1, 1] as specified.
    
    Components:
        x_speed: Normalized user velocity [0, 1]
        x_rsrp: Normalized signal quality per RAT [-1, 1]
        x_interference: Normalized interference level [0, 1]
        x_congestion: Network load/congestion [0, 1]
        x_location: Geographic coordinates [R^2]
        x_time: Normalized circadian pattern [0, 1]
        x_battery: Battery level [0, 1]
        x_latency_variance: Latency variance measure [R]
    """

    # Normalization bounds
    SPEED_MAX_KMH = 150.0  # Maximum expected user speed
    RSRP_MIN_DBM = -140.0  # Minimum signal strength
    RSRP_MAX_DBM = -50.0   # Maximum signal strength
    INTERFERENCE_MAX = 1.0  # Maximum normalized interference
    CONGESTION_MAX = 1000   # Maximum expected concurrent users
    LATENCY_MAX_MS = 500.0  # Maximum latency for variance calculation

    def __init__(self, dimension: int = 8):
        """Initialize context vector.
        
        Args:
            dimension: Dimensionality of context vector (default 8)
        """
        self.dimension = dimension
        self.vector = np.zeros(dimension)
        self.component_names = [
            'speed', 'rsrp', 'interference', 'congestion',
            'lat', 'lon', 'time', 'battery'
        ]
        if dimension != len(self.component_names):
            logger.warning(
                f"Dimension mismatch: {dimension} vs {len(self.component_names)}"
            )

    def construct_from_measurements(
        self, measurements: RawContextMeasurements
    ) -> np.ndarray:
        """Construct normalized context vector from raw measurements.
        
        Args:
            measurements: Raw measurements object
            
        Returns:
            Normalized context vector x_t ∈ R^d
        """
        self.vector = np.zeros(self.dimension)

        # Component 1: Normalized User Speed [0, 1]
        # x_speed = v_t / v_max
        self.vector[0] = np.clip(
            measurements.user_speed / self.SPEED_MAX_KMH,
            0.0, 1.0
        )
        logger.debug(f"Speed component: {self.vector[0]:.3f}")

        # Component 2: RSRP (average across available RATs) [-1, 1]
        # Normalized to [-1, 1] where -1 = worst signal, 1 = best signal
        if measurements.rsrp_values:
            rsrp_avg = np.mean(list(measurements.rsrp_values.values()))
            self.vector[1] = self._normalize_rsrp(rsrp_avg)
        logger.debug(f"RSRP component: {self.vector[1]:.3f}")

        # Component 3: Normalized Interference [0, 1]
        self.vector[2] = np.clip(
            measurements.interference_level / self.INTERFERENCE_MAX,
            0.0, 1.0
        )
        logger.debug(f"Interference component: {self.vector[2]:.3f}")

        # Component 4: Network Congestion [0, 1]
        self.vector[3] = np.clip(
            measurements.congestion / self.CONGESTION_MAX,
            0.0, 1.0
        )
        logger.debug(f"Congestion component: {self.vector[3]:.3f}")

        # Component 5: User Latitude (raw, not normalized for now)
        self.vector[4] = np.clip(
            measurements.user_latitude / 90.0,  # Normalize by max latitude
            -1.0, 1.0
        )
        logger.debug(f"Latitude component: {self.vector[4]:.3f}")

        # Component 6: Battery Level [0, 1]
        self.vector[5] = np.clip(
            measurements.battery_level / 100.0,
            0.0, 1.0
        )
        logger.debug(f"Battery component: {self.vector[5]:.3f}")

        # Component 7: Time of Day [0, 1] (circadian pattern)
        self.vector[6] = (measurements.time_of_day % 24) / 24.0
        logger.debug(f"Time component: {self.vector[6]:.3f}")

        # Component 8: Latency Variance [0, 1]
        # Use normalized coefficient of variation
        if len(measurements.latency_history) > 1:
            latency_mean = np.mean(measurements.latency_history)
            if latency_mean > 0:
                latency_cv = np.std(measurements.latency_history) / latency_mean
                self.vector[7] = np.clip(latency_cv, 0.0, 1.0)
            else:
                self.vector[7] = 0.0
        else:
            self.vector[7] = 0.0
        logger.debug(f"Latency variance component: {self.vector[7]:.3f}")

        return self.vector.copy()

    def _normalize_rsrp(self, rsrp_dbm: float) -> float:
        """Normalize RSRP from dBm to [-1, 1] range.
        
        Args:
            rsrp_dbm: RSRP value in dBm (negative)
            
        Returns:
            Normalized RSRP in [-1, 1]
        """
        # Clamp to valid range
        rsrp_clamped = np.clip(
            rsrp_dbm,
            self.RSRP_MIN_DBM,
            self.RSRP_MAX_DBM
        )
        # Linear scaling to [-1, 1]
        normalized = -1 + 2 * (
            (rsrp_clamped - self.RSRP_MIN_DBM) /
            (self.RSRP_MAX_DBM - self.RSRP_MIN_DBM)
        )
        return float(normalized)

    def get_vector(self) -> np.ndarray:
        """Get the current context vector.
        
        Returns:
            Context vector x_t
        """
        return self.vector.copy()

    def distance_to(self, other: np.ndarray) -> float:
        """Compute Euclidean distance to another context vector.
        
        Args:
            other: Another context vector
            
        Returns:
            Euclidean distance
        """
        return float(np.linalg.norm(self.vector - other))

    def __repr__(self) -> str:
        """String representation of context vector."""
        components_str = ", ".join(
            f"{name}={val:.3f}" 
            for name, val in zip(self.component_names, self.vector[:len(self.component_names)])
        )
        return f"ContextVector({components_str})"
