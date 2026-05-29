"""Signal strength measurement and modeling for RAT-specific RSRP values.

This module provides realistic signal strength (RSRP) measurement models for each
Radio Access Technology, enabling the SC-CMAB algorithm to make context-dependent
decisions based on actual signal conditions.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from enum import Enum
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class RATType(Enum):
    """Radio Access Technologies."""
    TETRA_TMO = "TETRA-TMO"
    TETRA_DMO = "TETRA-DMO"
    LTE = "LTE"
    NR_5G = "5G"
    NR_SIDELINK = "NR-SideLink"
    SATELLITE = "Satellite"
    MANET = "MANET"


@dataclass
class SignalStrengthConfig:
    """Configuration for RAT-specific signal strength models.
    
    Attributes:
        rat_type: Type of RAT
        rsrp_min_dbm: Minimum detectable RSRP (typically -140 to -130 dBm)
        rsrp_max_dbm: Maximum RSRP at close range (typically -50 to -30 dBm)
        rsrp_reference_dbm: RSRP at 1 km reference distance
        path_loss_exponent: Free-space path loss exponent (typically 2.0-4.0)
        noise_std_dev_dbm: Standard deviation of measurement noise
        fading_model: Fading model type ('rayleigh', 'rician', 'lognormal')
        rice_factor_db: Rician K-factor for LOS/NLOS conditions
        shadow_fading_std_db: Shadow fading standard deviation
        max_range_m: Maximum practical range
    """
    rat_type: RATType
    rsrp_min_dbm: float
    rsrp_max_dbm: float
    rsrp_reference_dbm: float  # RSRP at 1 km
    path_loss_exponent: float
    noise_std_dev_dbm: float
    fading_model: str
    rice_factor_db: float = 5.0
    shadow_fading_std_db: float = 8.0
    max_range_m: float = 35000.0


class SignalStrengthModels:
    """RAT-specific signal strength models based on real-world characteristics."""

    # Signal strength parameters for each RAT
    RAT_SIGNAL_CONFIGS = {
        RATType.TETRA_TMO: SignalStrengthConfig(
            rat_type=RATType.TETRA_TMO,
            rsrp_min_dbm=-100.0,      # TETRA receivers are robust
            rsrp_max_dbm=-30.0,
            rsrp_reference_dbm=-75.0,  # -75 dBm at 1 km (typical for 380 MHz)
            path_loss_exponent=3.5,    # Lower frequency = longer range
            noise_std_dev_dbm=2.5,     # Stable measurements
            fading_model='lognormal',  # Outdoor suburban/urban
            rice_factor_db=4.0,        # Mixed LOS/NLOS
            shadow_fading_std_db=7.5,
            max_range_m=30000.0
        ),
        RATType.TETRA_DMO: SignalStrengthConfig(
            rat_type=RATType.TETRA_DMO,
            rsrp_min_dbm=-105.0,       # Slightly lower range than TMO
            rsrp_max_dbm=-25.0,
            rsrp_reference_dbm=-70.0,  # -70 dBm at 1 km
            path_loss_exponent=3.8,    # P2P direct path loss
            noise_std_dev_dbm=3.0,     # More variation in peer-to-peer
            fading_model='rayleigh',   # More fading in direct mode
            rice_factor_db=2.0,        # Mostly NLOS in DMO
            shadow_fading_std_db=9.0,  # Higher variability
            max_range_m=3000.0         # Limited to ~3 km
        ),
        RATType.LTE: SignalStrengthConfig(
            rat_type=RATType.LTE,
            rsrp_min_dbm=-130.0,       # LTE standard minimum
            rsrp_max_dbm=-40.0,        # LTE close range
            rsrp_reference_dbm=-85.0,  # -85 dBm at 1 km (1.8 GHz)
            path_loss_exponent=3.8,    # Urban propagation
            noise_std_dev_dbm=3.5,     # Moderate variation
            fading_model='lognormal',  # Realistic urban/suburban
            rice_factor_db=5.0,        # Moderate LOS probability
            shadow_fading_std_db=8.0,  # Standard urban shadow fading
            max_range_m=35000.0
        ),
        RATType.NR_5G: SignalStrengthConfig(
            rat_type=RATType.NR_5G,
            rsrp_min_dbm=-140.0,       # 5G receivers very sensitive
            rsrp_max_dbm=-45.0,        # 5G close range
            rsrp_reference_dbm=-95.0,  # -95 dBm at 1 km (3.5 GHz, high frequency)
            path_loss_exponent=4.2,    # High frequency = steeper path loss
            noise_std_dev_dbm=4.0,     # More measurement noise
            fading_model='rician',     # More LOS in urban 5G deployments
            rice_factor_db=8.0,        # High LOS probability with beamforming
            shadow_fading_std_db=6.5,  # Better controlled by beamforming
            max_range_m=5000.0         # Shorter range than LTE
        ),
        RATType.NR_SIDELINK: SignalStrengthConfig(
            rat_type=RATType.NR_SIDELINK,
            rsrp_min_dbm=-120.0,       # D2D detection threshold
            rsrp_max_dbm=-20.0,        # Very close devices
            rsrp_reference_dbm=-80.0,  # -80 dBm at 1 km (D2D direct)
            path_loss_exponent=2.5,    # Shorter distance propagation
            noise_std_dev_dbm=2.0,     # Clean D2D link
            fading_model='rician',     # Often LOS in D2D
            rice_factor_db=6.0,        # Good LOS probability
            shadow_fading_std_db=5.0,  # Minimal shadowing at short range
            max_range_m=1000.0         # ~1 km range
        ),
        RATType.SATELLITE: SignalStrengthConfig(
            rat_type=RATType.SATELLITE,
            rsrp_min_dbm=-160.0,       # Very weak satellite signal
            rsrp_max_dbm=-110.0,       # Satellite at horizon
            rsrp_reference_dbm=-135.0, # Weak but predictable
            path_loss_exponent=2.0,    # Free space path loss
            noise_std_dev_dbm=1.5,     # Very stable (no fading at altitude)
            fading_model='rician',     # Always LOS to satellite
            rice_factor_db=12.0,       # Strong LOS component
            shadow_fading_std_db=3.0,  # Minimal fading (atmospheric effects)
            max_range_m=float('inf')   # Global coverage
        ),
        RATType.MANET: SignalStrengthConfig(
            rat_type=RATType.MANET,
            rsrp_min_dbm=-110.0,       # Ad-hoc mesh detection
            rsrp_max_dbm=-35.0,        # Close mesh peers
            rsrp_reference_dbm=-75.0,  # -75 dBm at 1 km (2.4 GHz ISM)
            path_loss_exponent=3.2,    # Indoor/outdoor mesh
            noise_std_dev_dbm=3.5,     # Variable mesh conditions
            fading_model='rayleigh',   # Fading in NLOS mesh
            rice_factor_db=1.0,        # Mostly NLOS (self-organizing)
            shadow_fading_std_db=10.0, # High variability in mesh
            max_range_m=1000.0         # Per-hop range ~1 km
        )
    }

    def __init__(self, rat_type: RATType):
        """Initialize signal strength model for a specific RAT.
        
        Args:
            rat_type: Type of RAT
        """
        if rat_type not in self.RAT_SIGNAL_CONFIGS:
            raise ValueError(f"Unknown RAT type: {rat_type}")
        
        self.config = self.RAT_SIGNAL_CONFIGS[rat_type]
        self.rat_type = rat_type
        self.measurement_history: List[float] = []
        logger.info(f"SignalStrengthModel initialized for {rat_type.value}")

    def measure_path_loss(
        self,
        distance_m: float,
        los_probability: float = 0.5
    ) -> float:
        """Calculate path loss using free-space/urban propagation model.
        
        Path Loss (dB) = PL(d0) + 10*n*log10(d/d0) + X_sigma
        
        Args:
            distance_m: Distance to transmitter (meters)
            los_probability: Probability of LOS condition (0-1)
            
        Returns:
            Path loss in dB
        """
        d0 = 1000.0  # Reference distance 1 km
        
        # Base path loss at reference distance
        pl_d0 = -self.config.rsrp_reference_dbm
        
        # Distance-dependent path loss
        if distance_m < d0:
            distance_m = d0  # Don't allow closer than reference
        
        distance_loss = 10 * self.config.path_loss_exponent * np.log10(distance_m / d0)
        
        # Shadow fading (lognormal model)
        shadow_fading = np.random.normal(0, self.config.shadow_fading_std_db)
        
        path_loss = pl_d0 + distance_loss + shadow_fading
        return float(path_loss)

    def measure_fading_effect(
        self,
        distance_m: float,
        los_condition: Optional[bool] = None
    ) -> float:
        """Generate fading effect based on RAT-specific model.
        
        Args:
            distance_m: Distance to transmitter
            los_condition: True for LOS, False for NLOS, None for probabilistic
            
        Returns:
            Fading effect in dB
        """
        if los_condition is None:
            # Calculate LOS probability based on distance and Rician K-factor
            k_linear = 10 ** (self.config.rice_factor_db / 10)
            los_probability = k_linear / (k_linear + 1)
            los_condition = np.random.random() < los_probability

        if self.config.fading_model == 'rayleigh':
            # Rayleigh fading: |H|^2 follows Rayleigh distribution
            amplitude = np.random.rayleigh(scale=1.0)
            fading_db = 20 * np.log10(amplitude)
            # Rayleigh is deep fading, constrain to reasonable range
            fading_db = np.clip(fading_db, -20, 5)
            
        elif self.config.fading_model == 'rician':
            # Rician fading: mixture of LOS + scattered components
            k_linear = 10 ** (self.config.rice_factor_db / 10)
            # LOS component strength
            los_amplitude = np.sqrt(k_linear / (k_linear + 1))
            # Scattered component (Rayleigh)
            scatter_amplitude = np.sqrt(1 / (k_linear + 1))
            
            los_component = los_amplitude
            scatter_component = scatter_amplitude * (
                np.random.normal(0, 1) + 1j * np.random.normal(0, 1)
            )
            total_amplitude = np.abs(los_component + scatter_component)
            fading_db = 20 * np.log10(total_amplitude)
            
        elif self.config.fading_model == 'lognormal':
            # Lognormal fading: slow fading in urban environments
            # Use smaller standard deviation than shadow fading
            fading_db = np.random.normal(0, self.config.shadow_fading_std_db * 0.4)
            
        else:
            fading_db = 0.0
        
        return float(fading_db)

    def measure_rsrp(
        self,
        distance_m: float,
        los_condition: Optional[bool] = None,
        add_noise: bool = True
    ) -> float:
        """Measure RSRP for this RAT at given distance.
        
        RSRP (dBm) = TX_Power - Path_Loss - Fading + Antenna_Gain
        
        This is the main method to get realistic signal strength measurements
        that vary based on propagation conditions.
        
        Args:
            distance_m: Distance to transmitter (meters)
            los_condition: Line-of-sight condition (None = probabilistic)
            add_noise: Whether to add measurement noise
            
        Returns:
            RSRP measurement in dBm
        """
        # Get path loss
        path_loss = self.measure_path_loss(distance_m, los_probability=0.5)
        
        # Get fading effect
        fading = self.measure_fading_effect(distance_m, los_condition)
        
        # Calculate RSRP
        # Assuming 20 dBm transmit power, 2 dBi antenna gain
        tx_power_dbm = 20.0
        antenna_gain_dbm = 2.0
        rsrp = tx_power_dbm + antenna_gain_dbm - path_loss + fading
        
        # Add measurement noise
        if add_noise:
            measurement_noise = np.random.normal(0, self.config.noise_std_dev_dbm)
            rsrp += measurement_noise
        
        # Clamp to valid RSRP range
        rsrp = np.clip(rsrp, self.config.rsrp_min_dbm, self.config.rsrp_max_dbm)
        
        self.measurement_history.append(rsrp)
        return float(rsrp)

    def get_signal_statistics(self) -> Dict:
        """Get statistics of signal measurements.
        
        Returns:
            Dictionary with signal statistics
        """
        if not self.measurement_history:
            return {'count': 0, 'mean': 0, 'std': 0, 'min': 0, 'max': 0}
        
        history = np.array(self.measurement_history)
        return {
            'count': len(history),
            'mean': float(np.mean(history)),
            'std': float(np.std(history)),
            'min': float(np.min(history)),
            'max': float(np.max(history)),
            'median': float(np.median(history))
        }


class MultiRATSignalSimulator:
    """Simulates realistic signal strength for all 7 RATs simultaneously.
    
    This class manages signal measurements for all available RATs, allowing
    the SC-CMAB algorithm to make decisions based on realistic signal conditions.
    """

    def __init__(self):
        """Initialize simulator with models for all RATs."""
        self.models: Dict[RATType, SignalStrengthModels] = {}
        for rat_type in RATType:
            self.models[rat_type] = SignalStrengthModels(rat_type)
        logger.info("MultiRATSignalSimulator initialized with 7 RATs")

    def measure_all_rats(
        self,
        distances_m: Dict[RATType, float],
        los_conditions: Optional[Dict[RATType, bool]] = None,
        add_noise: bool = True
    ) -> Dict[RATType, float]:
        """Measure RSRP for all RATs at given distances.
        
        Args:
            distances_m: Dictionary of distances per RAT (in meters)
            los_conditions: Optional LOS conditions per RAT
            add_noise: Whether to add measurement noise
            
        Returns:
            Dictionary of RSRP measurements per RAT
        """
        measurements = {}
        for rat_type, model in self.models.items():
            distance = distances_m.get(rat_type, float('inf'))
            los = los_conditions.get(rat_type) if los_conditions else None
            rsrp = model.measure_rsrp(distance, los, add_noise)
            measurements[rat_type] = rsrp
            logger.debug(f"{rat_type.value}: {rsrp:.1f} dBm at {distance:.0f}m")
        
        return measurements

    def get_best_signal_rat(self) -> Tuple[RATType, float]:
        """Get RAT with strongest signal.
        
        Returns:
            Tuple of (RAT type, RSRP value) for RAT with best signal
        """
        best_rat = None
        best_rsrp = float('-inf')
        
        for rat_type, model in self.models.items():
            if model.measurement_history:
                latest_rsrp = model.measurement_history[-1]
                if latest_rsrp > best_rsrp:
                    best_rsrp = latest_rsrp
                    best_rat = rat_type
        
        return (best_rat, best_rsrp) if best_rat else (None, float('-inf'))

    def get_rat_signal_quality(self, rat_type: RATType) -> float:
        """Get current signal quality (0-1) for a RAT.
        
        Args:
            rat_type: Type of RAT
            
        Returns:
            Quality score 0-1 (0=worst, 1=best)
        """
        model = self.models.get(rat_type)
        if not model or not model.measurement_history:
            return 0.0
        
        config = model.config
        rsrp = model.measurement_history[-1]
        
        # Normalize RSRP to [0, 1] scale
        if rsrp >= config.rsrp_max_dbm:
            return 1.0
        elif rsrp <= config.rsrp_min_dbm:
            return 0.0
        else:
            return float(
                (rsrp - config.rsrp_min_dbm) /
                (config.rsrp_max_dbm - config.rsrp_min_dbm)
            )

    def get_all_signal_qualities(self) -> Dict[RATType, float]:
        """Get signal qualities for all RATs.
        
        Returns:
            Dictionary of signal quality scores (0-1) per RAT
        """
        return {
            rat_type: self.get_rat_signal_quality(rat_type)
            for rat_type in RATType
        }

    def print_signal_report(self):
        """Print detailed signal measurement report for all RATs."""
        print("\n" + "="*80)
        print("SIGNAL STRENGTH REPORT FOR ALL RATs")
        print("="*80)
        
        for rat_type, model in self.models.items():
            stats = model.get_signal_statistics()
            quality = self.get_rat_signal_quality(rat_type)
            
            print(f"\n{rat_type.value}:")
            print(f"  Latest RSRP:     {model.measurement_history[-1]:.1f} dBm" 
                  if model.measurement_history else "  No measurements")
            print(f"  Mean RSRP:       {stats['mean']:.1f} dBm")
            print(f"  Std Dev:         {stats['std']:.1f} dBm")
            print(f"  Range:           {stats['min']:.1f} to {stats['max']:.1f} dBm")
            print(f"  Signal Quality:  {quality:.1%}")
            print(f"  Measurements:    {stats['count']}")
        
        print("\n" + "="*80)
        
        # Show best RAT
        best_rat, best_rsrp = self.get_best_signal_rat()
        if best_rat:
            print(f"\nBest Signal RAT: {best_rat.value} ({best_rsrp:.1f} dBm)")
