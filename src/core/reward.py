"""Reward function definition for SC-CMAB RAT selection.

Implements the context-dependent, multi-objective reward function that combines
throughput, latency, and reliability metrics.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class RewardComponent(Enum):
    """Components of the multi-objective reward."""
    THROUGHPUT = "throughput"
    LATENCY = "latency"
    RELIABILITY = "reliability"


@dataclass
class RewardConfig:
    """Configuration for reward function.
    
    Attributes:
        throughput_weight: Weight for throughput component
        latency_weight: Weight for latency component
        reliability_weight: Weight for reliability component
        max_throughput_mbps: Normalization constant for throughput
        latency_threshold_ms: Target latency threshold
        latency_max_ms: Maximum acceptable latency
        max_drop_rate: Maximum acceptable packet drop rate
    """
    throughput_weight: float = 0.3
    latency_weight: float = 0.4
    reliability_weight: float = 0.3
    max_throughput_mbps: float = 500.0
    latency_threshold_ms: float = 50.0
    latency_max_ms: float = 200.0
    max_drop_rate: float = 0.01

    def normalize_weights(self):
        """Normalize weights to sum to 1.0."""
        total = self.throughput_weight + self.latency_weight + self.reliability_weight
        if total > 0:
            self.throughput_weight /= total
            self.latency_weight /= total
            self.reliability_weight /= total


class RewardFunction:
    """Multi-objective reward function for RAT selection.
    
    Implements:
    r(a, x_t) = w_tput * r_tput(a, x_t) + w_lat * r_lat(a, x_t) + w_rel * r_rel(a, x_t)
    
    Where:
        - r_tput: Throughput component [0, 1]
        - r_lat: Latency component [0, 1]
        - r_rel: Reliability component [0, 1]
        - w_*: Context-dependent weights
    """

    def __init__(self, config: Optional[RewardConfig] = None):
        """Initialize reward function.
        
        Args:
            config: Reward configuration (uses defaults if None)
        """
        self.config = config or RewardConfig()
        self.config.normalize_weights()
        self.component_history: Dict = {
            RewardComponent.THROUGHPUT: [],
            RewardComponent.LATENCY: [],
            RewardComponent.RELIABILITY: []
        }
        logger.info(
            f"RewardFunction initialized with weights: "
            f"tput={self.config.throughput_weight:.2f}, "
            f"lat={self.config.latency_weight:.2f}, "
            f"rel={self.config.reliability_weight:.2f}"
        )

    def compute_throughput_component(self, measured_throughput: float) -> float:
        """Compute throughput reward component r_tput(a, x_t).
        
        r_tput = min(Tput_a(t), Tput_max) / Tput_max ∈ [0, 1]
        
        Args:
            measured_throughput: Measured throughput in Mbps
            
        Returns:
            Throughput reward component [0, 1]
        """
        normalized = np.clip(
            measured_throughput / self.config.max_throughput_mbps,
            0.0, 1.0
        )
        self.component_history[RewardComponent.THROUGHPUT].append(normalized)
        return float(normalized)

    def compute_latency_component(self, measured_latency: float) -> float:
        """Compute latency reward component r_lat(a, x_t).
        
        Piecewise function:
        - If Lat < Lat_threshold: r_lat = 1
        - If Lat_threshold <= Lat < Lat_max: r_lat = (Lat_max - Lat) / (Lat_max - Lat_threshold)
        - If Lat >= Lat_max: r_lat = 0
        
        Args:
            measured_latency: Measured latency in ms
            
        Returns:
            Latency reward component [0, 1]
        """
        if measured_latency < self.config.latency_threshold_ms:
            reward = 1.0
        elif measured_latency < self.config.latency_max_ms:
            reward = (
                (self.config.latency_max_ms - measured_latency) /
                (self.config.latency_max_ms - self.config.latency_threshold_ms)
            )
        else:
            reward = 0.0

        self.component_history[RewardComponent.LATENCY].append(reward)
        return float(reward)

    def compute_reliability_component(
        self,
        packet_drop_rate: float,
        rsrp_variance: float
    ) -> float:
        """Compute reliability reward component r_rel(a, x_t).
        
        r_rel = (1 - P_drop) * (1 - σ_rsrp_normalized)
        
        Args:
            packet_drop_rate: Observed packet drop rate [0, 1]
            rsrp_variance: Normalized RSRP variance [0, 1]
            
        Returns:
            Reliability reward component [0, 1]
        """
        drop_factor = max(0.0, 1.0 - packet_drop_rate)
        variance_factor = max(0.0, 1.0 - np.clip(rsrp_variance, 0.0, 1.0))
        reward = drop_factor * variance_factor

        self.component_history[RewardComponent.RELIABILITY].append(float(reward))
        return float(reward)

    def compute_total_reward(
        self,
        throughput_mbps: float,
        latency_ms: float,
        packet_drop_rate: float,
        rsrp_variance: float,
        context_vector: Optional[np.ndarray] = None
    ) -> float:
        """Compute total multi-objective reward.
        
        Args:
            throughput_mbps: Measured throughput (Mbps)
            latency_ms: Measured latency (ms)
            packet_drop_rate: Measured packet drop rate [0, 1]
            rsrp_variance: Signal variance [0, 1]
            context_vector: Optional context vector for adaptive weighting
            
        Returns:
            Total reward [0, 1]
        """
        r_tput = self.compute_throughput_component(throughput_mbps)
        r_lat = self.compute_latency_component(latency_ms)
        r_rel = self.compute_reliability_component(packet_drop_rate, rsrp_variance)

        # Get context-adaptive weights if context provided
        weights = self._get_adaptive_weights(context_vector)

        total_reward = (
            weights[RewardComponent.THROUGHPUT] * r_tput +
            weights[RewardComponent.LATENCY] * r_lat +
            weights[RewardComponent.RELIABILITY] * r_rel
        )

        logger.debug(
            f"Reward components: tput={r_tput:.3f}, lat={r_lat:.3f}, "
            f"rel={r_rel:.3f} → total={total_reward:.3f}"
        )

        return float(np.clip(total_reward, 0.0, 1.0))

    def _get_adaptive_weights(
        self,
        context_vector: Optional[np.ndarray]
    ) -> Dict[RewardComponent, float]:
        """Get context-adaptive weights for reward components.
        
        For mission-critical scenarios (high speed, low battery):
        - Increase reliability weight
        - Decrease throughput weight
        
        Args:
            context_vector: Context vector [speed, rsrp, interference, congestion, ...]
            
        Returns:
            Dictionary with adaptive weights
        """
        weights = {
            RewardComponent.THROUGHPUT: self.config.throughput_weight,
            RewardComponent.LATENCY: self.config.latency_weight,
            RewardComponent.RELIABILITY: self.config.reliability_weight
        }

        if context_vector is None or len(context_vector) < 6:
            return weights

        # Extract context features
        user_speed = context_vector[0]  # [0, 1]
        battery_level = context_vector[5]  # [0, 1]

        # Adjust weights based on context
        if user_speed > 0.7:  # High mobility
            # Increase reliability importance
            weights[RewardComponent.RELIABILITY] *= 1.3
            weights[RewardComponent.THROUGHPUT] *= 0.8

        if battery_level < 0.2:  # Low battery
            # Reduce power-hungry high-throughput preference
            weights[RewardComponent.THROUGHPUT] *= 0.7
            weights[RewardComponent.RELIABILITY] *= 1.2

        # Renormalize weights
        total = sum(weights.values())
        for component in weights:
            weights[component] /= total

        return weights

    def get_component_statistics(self) -> Dict:
        """Get statistics of reward components across history.
        
        Returns:
            Dictionary with component statistics
        """
        stats = {}
        for component, history in self.component_history.items():
            if history:
                stats[component.value] = {
                    'mean': float(np.mean(history)),
                    'std': float(np.std(history)),
                    'min': float(np.min(history)),
                    'max': float(np.max(history)),
                    'count': len(history)
                }
        return stats
