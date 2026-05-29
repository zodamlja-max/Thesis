"""Safety constraints definition for SC-CMAB RAT selection.

This module implements the mathematical safety constraint framework including
hard constraints and probabilistic CVaR-based constraints.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from enum import Enum
import logging
from scipy import stats

logger = logging.getLogger(__name__)


class ConstraintType(Enum):
    """Types of safety constraints."""
    LATENCY = "latency"           # g1: E[Latency] <= Lat_max
    CONNECTION_CONTINUITY = "connection"  # g2: P(Disconnection) <= p_max
    SIGNAL_QUALITY = "signal"     # g3: RSRP >= RSRP_min
    THROUGHPUT_ADEQUACY = "throughput"   # g4: E[Throughput] >= Tput_min
    ENERGY_EFFICIENCY = "energy"  # g5: Energy/bit <= max_efficiency


@dataclass
class ConstraintParameters:
    """Parameters for safety constraints.
    
    Attributes:
        constraint_type: Type of constraint
        threshold: Main threshold value
        safety_margin: Additional safety margin
        cvaar_confidence: CVaR confidence level (1-alpha), e.g., 0.95
        is_hard: Whether this is a hard constraint (must never violate)
        enforcement_level: How strictly to enforce (0-1)
    """
    constraint_type: ConstraintType
    threshold: float  # Main constraint threshold
    safety_margin: float = 0.1  # Percentage margin
    cvaar_confidence: float = 0.95  # 95% confidence by default
    is_hard: bool = True  # Hard constraint by default
    enforcement_level: float = 1.0  # Full enforcement by default

    @property
    def alpha(self) -> float:
        """Get alpha (1 - confidence level) for CVaR calculations."""
        return 1.0 - self.cvaar_confidence


class SafeConstraintSet:
    """Set of safety constraints for mission-critical RAT selection.
    
    Implements the constraint set g_a(x_t) such that:
    A_t^safe = {a ∈ A_t : g_a(x_t) ≤ 0, CVaR[g_a(x_t)] ≤ 0}
    """

    # Default safety thresholds for first responders
    DEFAULT_CONSTRAINTS = {
        ConstraintType.LATENCY: ConstraintParameters(
            constraint_type=ConstraintType.LATENCY,
            threshold=100.0,  # 100 ms max latency
            safety_margin=0.2,  # 20% safety margin
            cvaar_confidence=0.95,
            is_hard=True,
            enforcement_level=1.0
        ),
        ConstraintType.CONNECTION_CONTINUITY: ConstraintParameters(
            constraint_type=ConstraintType.CONNECTION_CONTINUITY,
            threshold=0.01,  # 1% drop rate = 99% availability
            safety_margin=0.5,  # 50% safety margin
            cvaar_confidence=0.99,
            is_hard=True,
            enforcement_level=1.0
        ),
        ConstraintType.SIGNAL_QUALITY: ConstraintParameters(
            constraint_type=ConstraintType.SIGNAL_QUALITY,
            threshold=-130.0,  # -130 dBm minimum
            safety_margin=0.15,  # 15 dBm safety margin
            cvaar_confidence=0.95,
            is_hard=True,
            enforcement_level=1.0
        ),
        ConstraintType.THROUGHPUT_ADEQUACY: ConstraintParameters(
            constraint_type=ConstraintType.THROUGHPUT_ADEQUACY,
            threshold=1.0,  # 1 Mbps minimum
            safety_margin=0.2,
            cvaar_confidence=0.90,
            is_hard=False,
            enforcement_level=0.8
        ),
    }

    def __init__(self):
        """Initialize constraint set with default constraints."""
        self.constraints: Dict[ConstraintType, ConstraintParameters] = {}
        self.constraint_histories: Dict[ConstraintType, List[float]] = {}
        self.cvaar_estimates: Dict[ConstraintType, float] = {}
        self.violations_count: Dict[ConstraintType, int] = {}

        # Initialize with defaults
        for constraint_type, params in self.DEFAULT_CONSTRAINTS.items():
            self.add_constraint(params)

    def add_constraint(self, params: ConstraintParameters):
        """Add a constraint to the set.
        
        Args:
            params: Constraint parameters
        """
        self.constraints[params.constraint_type] = params
        self.constraint_histories[params.constraint_type] = []
        self.violations_count[params.constraint_type] = 0
        logger.info(f"Added constraint: {params.constraint_type.value} "
                   f"(threshold={params.threshold})")

    def evaluate_latency_constraint(
        self,
        measured_latency: float,
        estimated_latency_mean: float,
        estimated_latency_std: float
    ) -> float:
        """Evaluate latency constraint: g1_a(x_t) = E[Lat] - Lat_max
        
        Args:
            measured_latency: Actual measured latency (ms)
            estimated_latency_mean: Model estimate of mean latency
            estimated_latency_std: Model estimate of latency std dev
            
        Returns:
            Constraint violation (g1_a): ≤ 0 if satisfied
        """
        params = self.constraints[ConstraintType.LATENCY]
        adjusted_threshold = params.threshold * (1 - params.safety_margin)

        # Hard constraint: g1 = E[Lat] - Lat_max
        constraint_value = estimated_latency_mean - adjusted_threshold

        # Record for history
        self.constraint_histories[ConstraintType.LATENCY].append(measured_latency)

        if constraint_value > 0:
            self.violations_count[ConstraintType.LATENCY] += 1
            logger.warning(
                f"Latency constraint violated: {estimated_latency_mean:.1f} ms "
                f"vs threshold {adjusted_threshold:.1f} ms"
            )

        return float(constraint_value)

    def evaluate_connection_constraint(
        self,
        drop_rate: float,
        estimated_drop_probability: float
    ) -> float:
        """Evaluate connection continuity: g2_a(x_t) = P(Disconnection) - P_max
        
        Args:
            drop_rate: Observed drop rate
            estimated_drop_probability: Model estimate of disconnection probability
            
        Returns:
            Constraint violation (g2_a): ≤ 0 if satisfied
        """
        params = self.constraints[ConstraintType.CONNECTION_CONTINUITY]
        adjusted_threshold = params.threshold * (1 - params.safety_margin)

        constraint_value = estimated_drop_probability - adjusted_threshold

        self.constraint_histories[ConstraintType.CONNECTION_CONTINUITY].append(drop_rate)

        if constraint_value > 0:
            self.violations_count[ConstraintType.CONNECTION_CONTINUITY] += 1
            logger.warning(
                f"Connection constraint violated: {estimated_drop_probability:.4f} "
                f"vs threshold {adjusted_threshold:.4f}"
            )

        return float(constraint_value)

    def evaluate_signal_quality_constraint(
        self,
        measured_rsrp: float,
        estimated_rsrp_mean: float
    ) -> float:
        """Evaluate signal quality: g3_a(x_t) = -RSRP + RSRP_min
        
        Args:
            measured_rsrp: Measured RSRP (dBm)
            estimated_rsrp_mean: Estimated mean RSRP
            
        Returns:
            Constraint violation (g3_a): ≤ 0 if satisfied (higher RSRP is better)
        """
        params = self.constraints[ConstraintType.SIGNAL_QUALITY]
        # Note: RSRP is negative, more negative = worse
        # Apply safety margin (reduce threshold by margin amount)
        adjusted_threshold = params.threshold - params.safety_margin * 10  # 10 dBm units

        # g3 = -RSRP + RSRP_min, satisfied if RSRP >= RSRP_min
        constraint_value = -estimated_rsrp_mean + adjusted_threshold

        self.constraint_histories[ConstraintType.SIGNAL_QUALITY].append(measured_rsrp)

        if constraint_value > 0:
            self.violations_count[ConstraintType.SIGNAL_QUALITY] += 1
            logger.warning(
                f"Signal quality constraint violated: {estimated_rsrp_mean:.1f} dBm "
                f"vs threshold {adjusted_threshold:.1f} dBm"
            )

        return float(constraint_value)

    def evaluate_throughput_constraint(
        self,
        measured_throughput: float,
        estimated_throughput_mean: float
    ) -> float:
        """Evaluate throughput adequacy: g4_a(x_t) = Tput_min - E[Tput]
        
        Args:
            measured_throughput: Measured throughput (Mbps)
            estimated_throughput_mean: Estimated mean throughput
            
        Returns:
            Constraint violation (g4_a): ≤ 0 if satisfied
        """
        params = self.constraints[ConstraintType.THROUGHPUT_ADEQUACY]
        adjusted_threshold = params.threshold * (1 + params.safety_margin)

        # g4 = Tput_min - E[Tput], satisfied if E[Tput] >= Tput_min
        constraint_value = adjusted_threshold - estimated_throughput_mean

        self.constraint_histories[ConstraintType.THROUGHPUT_ADEQUACY].append(
            measured_throughput
        )

        if constraint_value > 0 and params.enforcement_level > 0.5:
            logger.warning(
                f"Throughput constraint violated: {estimated_throughput_mean:.1f} Mbps "
                f"vs threshold {adjusted_threshold:.1f} Mbps"
            )

        return float(constraint_value)

    def estimate_cvar(
        self,
        constraint_type: ConstraintType,
        samples: np.ndarray
    ) -> float:
        """Estimate CVaR for a constraint using empirical samples.
        
        CVaR_{1-α}[Z] = E[Z | Z ≥ VaR_{1-α}[Z]]
        
        Args:
            constraint_type: Type of constraint
            samples: Array of observed constraint violations
            
        Returns:
            CVaR estimate
        """
        if len(samples) < 2:
            return float(np.inf)

        params = self.constraints[constraint_type]
        alpha = params.alpha  # 1 - confidence level

        # Calculate VaR (quantile)
        var_quantile = np.quantile(samples, 1 - alpha)

        # Calculate CVaR as mean of values >= VaR
        cvar = np.mean(samples[samples >= var_quantile])

        self.cvaar_estimates[constraint_type] = float(cvar)
        logger.debug(
            f"CVaR estimate for {constraint_type.value}: {cvar:.3f} "
            f"(VaR: {var_quantile:.3f}, α={alpha:.3f})"
        )

        return float(cvar)

    def is_constraint_satisfied(
        self,
        constraint_type: ConstraintType,
        violation_value: float,
        use_cvar: bool = False
    ) -> bool:
        """Check if a constraint is satisfied.
        
        Args:
            constraint_type: Type of constraint
            violation_value: Constraint violation value (g_a)
            use_cvar: Whether to also check CVaR bound
            
        Returns:
            True if constraint is satisfied
        """
        params = self.constraints[constraint_type]

        # Hard constraint check
        if violation_value > 0 and params.is_hard:
            return False

        # CVaR check if requested
        if use_cvar and constraint_type in self.cvaar_estimates:
            cvar_value = self.cvaar_estimates[constraint_type]
            if cvar_value > 0:
                return False

        return True

    def get_safety_margin(
        self,
        constraint_type: ConstraintType,
        violation_value: float
    ) -> float:
        """Get remaining safety margin for a constraint.
        
        Positive margin means safe, negative means unsafe.
        
        Args:
            constraint_type: Type of constraint
            violation_value: Current violation value
            
        Returns:
            Safety margin (negative = violation)
        """
        params = self.constraints[constraint_type]
        # Margin = -violation_value * enforcement_level
        return -violation_value * params.enforcement_level

    def get_violation_summary(self) -> Dict:
        """Get summary of all constraint violations.
        
        Returns:
            Dictionary with violation counts and statistics
        """
        summary = {}
        for constraint_type, count in self.violations_count.items():
            history = self.constraint_histories[constraint_type]
            summary[constraint_type.value] = {
                'violation_count': count,
                'history_length': len(history),
                'max_violation': float(np.max(history)) if history else 0.0,
                'mean_violation': float(np.mean(history)) if history else 0.0,
                'cvar_estimate': self.cvaar_estimates.get(constraint_type, float('inf'))
            }
        return summary

    def __repr__(self) -> str:
        """String representation."""
        constraint_strs = [
            f"{ct.value}({p.threshold})" 
            for ct, p in self.constraints.items()
        ]
        return f"SafeConstraintSet({', '.join(constraint_strs)})"
