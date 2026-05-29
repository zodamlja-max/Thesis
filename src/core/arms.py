"""Radio Access Technology (RAT) arms definition for SC-CMAB with first responder RATs.

This module defines the available arms (RATs) in the multi-armed bandit problem,
including TETRA TMO/DMO, LTE, 5G, NR-Sidelink, Satellite, and MANET.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class RATType(Enum):
    """Enumeration of Radio Access Technologies for first responders."""
    TETRA_TMO = "TETRA-TMO"        # TETRA Terrestrial Mobile Operating
    TETRA_DMO = "TETRA-DMO"        # TETRA Direct Mode Operation
    LTE = "LTE"                    # Long-Term Evolution (4G)
    NR_5G = "5G"                   # 5G New Radio
    NR_SIDELINK = "NR-SideLink"    # 5G Device-to-Device
    SATELLITE = "Satellite"         # Satellite Communication
    MANET = "MANET"                # Mobile Ad-hoc Network


@dataclass
class RATCharacteristics:
    """Intrinsic characteristics of a RAT arm.
    
    Attributes:
        name: Human-readable RAT name
        rat_type: Type of RAT
        mean_throughput_kbps: Expected mean throughput (kbps)
        throughput_variance: Variance in throughput
        mean_latency_ms: Expected mean latency (ms)
        latency_variance: Variance in latency
        max_range_km: Maximum transmission range (km)
        frequency_band_mhz: Center frequency (MHz)
        bandwidth_mhz: Channel bandwidth (MHz)
        power_consumption_w: Average power consumption (Watts)
        availability_percentage: Historical availability (0-100%)
        cost_per_gb: Cost per GB transmitted (USD, 0 for unlimited)
        reliability: Estimated packet delivery ratio (0-1)
        jitter_ms: Average jitter (ms)
        infrastructure_required: Whether infrastructure is required
        optimal_user_speed_kmh: Optimal operating speed range (km/h)
    """
    name: str
    rat_type: RATType
    mean_throughput_kbps: float
    throughput_variance: float
    mean_latency_ms: float
    latency_variance: float
    max_range_km: float
    frequency_band_mhz: float
    bandwidth_mhz: float
    power_consumption_w: float
    availability_percentage: float
    cost_per_gb: float = 0.0
    reliability: float = 0.99
    jitter_ms: float = 10.0
    infrastructure_required: bool = True
    optimal_user_speed_kmh: tuple = (0, 50)  # (min, max) optimal speed
    discovery_required: bool = True


class ArmSet:
    """Set of available RAT arms for SC-CMAB first responder scenario.
    
    Manages the collection of available Radio Access Technologies specifically
    tailored for mission-critical first responder communications.
    """

    # Predefined RAT profiles based on specifications and real-world data
    PREDEFINED_RATS = {
        RATType.TETRA_TMO: RATCharacteristics(
            name="TETRA TMO (Terrestrial Mobile Operating)",
            rat_type=RATType.TETRA_TMO,
            mean_throughput_kbps=9.6,  # 2.4 kbps voice, up to 9.6 kbps data
            throughput_variance=2.0,
            mean_latency_ms=65.0,
            latency_variance=15.0,
            max_range_km=30.0,
            frequency_band_mhz=380,
            bandwidth_mhz=0.025,  # 25 kHz
            power_consumption_w=1.5,
            availability_percentage=99.5,
            reliability=0.995,
            jitter_ms=8.0,
            infrastructure_required=True,
            optimal_user_speed_kmh=(0, 120),
            discovery_required=False
        ),
        RATType.TETRA_DMO: RATCharacteristics(
            name="TETRA DMO (Direct Mode Operation)",
            rat_type=RATType.TETRA_DMO,
            mean_throughput_kbps=4.8,  # 2.4 kbps voice primary
            throughput_variance=1.0,
            mean_latency_ms=35.0,
            latency_variance=8.0,
            max_range_km=3.0,  # Line-of-sight dependent, ~3 km typical
            frequency_band_mhz=380,
            bandwidth_mhz=0.025,  # 25 kHz
            power_consumption_w=1.2,
            availability_percentage=97.0,  # Limited by range
            reliability=0.97,
            jitter_ms=5.0,
            infrastructure_required=False,  # Peer-to-peer
            optimal_user_speed_kmh=(0, 50),
            discovery_required=False
        ),
        RATType.LTE: RATCharacteristics(
            name="LTE (4G Long-Term Evolution)",
            rat_type=RATType.LTE,
            mean_throughput_kbps=50000.0,  # 50 Mbps average
            throughput_variance=100000.0,
            mean_latency_ms=60.0,
            latency_variance=30.0,
            max_range_km=35.0,
            frequency_band_mhz=1800,
            bandwidth_mhz=20.0,
            power_consumption_w=3.5,
            availability_percentage=98.5,
            reliability=0.985,
            jitter_ms=12.0,
            cost_per_gb=0.0,  # Assume flat-rate subscription
            infrastructure_required=True,
            optimal_user_speed_kmh=(0, 250),
            discovery_required=False
        ),
        RATType.NR_5G: RATCharacteristics(
            name="5G NR (New Radio)",
            rat_type=RATType.NR_5G,
            mean_throughput_kbps=500000.0,  # 500 Mbps average
            throughput_variance=2000000.0,
            mean_latency_ms=5.0,  # Ultra-low latency
            latency_variance=2.0,
            max_range_km=5.0,  # Shorter range than LTE
            frequency_band_mhz=3500,
            bandwidth_mhz=100.0,
            power_consumption_w=5.0,
            availability_percentage=95.0,  # Growing, not everywhere yet
            reliability=0.98,
            jitter_ms=1.0,  # Very low jitter
            infrastructure_required=True,
            optimal_user_speed_kmh=(0, 300),
            discovery_required=False
        ),
        RATType.NR_SIDELINK: RATCharacteristics(
            name="NR-Sidelink (5G D2D / V2X)",
            rat_type=RATType.NR_SIDELINK,
            mean_throughput_kbps=100000.0,  # 100 Mbps (device-dependent)
            throughput_variance=50000.0,
            mean_latency_ms=25.0,  # Lower than LTE due to direct link
            latency_variance=12.0,
            max_range_km=1.0,  # Direct device-to-device, short range
            frequency_band_mhz=3500,
            bandwidth_mhz=50.0,
            power_consumption_w=2.5,
            availability_percentage=96.0,  # Limited by proximity to other devices
            reliability=0.96,
            jitter_ms=3.0,
            infrastructure_required=False,  # Can work without infrastructure
            optimal_user_speed_kmh=(0, 100),  # Degrades at high speed
            discovery_required=True
        ),
        RATType.SATELLITE: RATCharacteristics(
            name="Satellite Communication",
            rat_type=RATType.SATELLITE,
            mean_throughput_kbps=10000.0,  # 10 Mbps (limited bandwidth)
            throughput_variance=5000.0,
            mean_latency_ms=600.0,  # Geostationary satellite latency
            latency_variance=100.0,
            max_range_km=float('inf'),  # Global coverage
            frequency_band_mhz=2000,
            bandwidth_mhz=50.0,
            power_consumption_w=2.0,
            availability_percentage=99.0,  # Very reliable
            reliability=0.995,
            jitter_ms=50.0,  # Higher jitter due to orbital mechanics
            cost_per_gb=50.0,  # Very expensive per GB
            infrastructure_required=False,  # Always available globally
            optimal_user_speed_kmh=(0, 500),  # Works at any speed
            discovery_required=False
        ),
        RATType.MANET: RATCharacteristics(
            name="MANET (Mobile Ad-hoc Network)",
            rat_type=RATType.MANET,
            mean_throughput_kbps=20000.0,  # 20 Mbps (mesh routing, variable)
            throughput_variance=10000.0,
            mean_latency_ms=100.0,  # Multi-hop introduces delay
            latency_variance=50.0,
            max_range_km=1.0,  # Per hop, can extend via mesh
            frequency_band_mhz=2400,  # Typically ISM band
            bandwidth_mhz=20.0,
            power_consumption_w=1.8,
            availability_percentage=88.0,  # Limited by network topology
            reliability=0.88,
            jitter_ms=20.0,  # Variable due to routing
            infrastructure_required=False,  # Self-organizing mesh
            optimal_user_speed_kmh=(0, 30),  # Degrades at high mobility
            discovery_required=True
        )
    }

    def __init__(self):
        """Initialize arm set with first responder RATs."""
        self.available_arms: Dict[RATType, RATCharacteristics] = {}
        self.accessible_arms: Dict[RATType, bool] = {}  # Accessibility at time t
        logger.info(f"ArmSet initialized with {len(self.PREDEFINED_RATS)} first responder RATs")

    def add_rat(self, rat_type: RATType, characteristics: Optional[RATCharacteristics] = None):
        """Add a RAT to the arm set.
        
        Args:
            rat_type: Type of RAT
            characteristics: RAT characteristics (uses predefined if None)
        """
        if characteristics is None:
            if rat_type in self.PREDEFINED_RATS:
                characteristics = self.PREDEFINED_RATS[rat_type]
            else:
                raise ValueError(f"Unknown RAT type and no characteristics provided: {rat_type}")
        
        self.available_arms[rat_type] = characteristics
        self.accessible_arms[rat_type] = False  # Initially not accessible
        logger.info(f"Added RAT: {characteristics.name}")

    def add_all_predefined_rats(self):
        """Add all predefined first responder RATs to the set."""
        for rat_type, characteristics in self.PREDEFINED_RATS.items():
            self.add_rat(rat_type, characteristics)
        logger.info(f"All {len(self.PREDEFINED_RATS)} RATs added to arm set")

    def set_accessibility(self, rat_type: RATType, is_accessible: bool):
        """Update accessibility status of a RAT.
        
        Args:
            rat_type: Type of RAT
            is_accessible: Whether RAT is currently accessible
        """
        if rat_type in self.available_arms:
            self.accessible_arms[rat_type] = is_accessible
            status = "accessible" if is_accessible else "not accessible"
            logger.debug(f"RAT {rat_type.value} is now {status}")
        else:
            logger.warning(f"RAT {rat_type.value} not in arm set")

    def get_accessible_arms(self) -> List[RATType]:
        """Get list of currently accessible RATs.
        
        Returns:
            List of accessible RAT types
        """
        return [
            rat_type for rat_type, is_accessible in self.accessible_arms.items()
            if is_accessible
        ]

    def get_arm_characteristics(self, rat_type: RATType) -> Optional[RATCharacteristics]:
        """Get characteristics of a specific RAT.
        
        Args:
            rat_type: Type of RAT
            
        Returns:
            RAT characteristics or None if not found
        """
        return self.available_arms.get(rat_type)

    def get_all_arms(self) -> List[RATType]:
        """Get list of all available RATs.
        
        Returns:
            List of all RAT types in this set
        """
        return list(self.available_arms.keys())

    def filter_by_latency_requirement(self, max_latency_ms: float) -> List[RATType]:
        """Filter RATs by maximum latency requirement.
        
        Args:
            max_latency_ms: Maximum acceptable latency in ms
            
        Returns:
            List of RAT types meeting latency requirement
        """
        return [
            rat_type for rat_type, chars in self.available_arms.items()
            if chars.mean_latency_ms <= max_latency_ms
        ]

    def filter_by_throughput_requirement(self, min_throughput_kbps: float) -> List[RATType]:
        """Filter RATs by minimum throughput requirement.
        
        Args:
            min_throughput_kbps: Minimum required throughput in kbps
            
        Returns:
            List of RAT types meeting throughput requirement
        """
        return [
            rat_type for rat_type, chars in self.available_arms.items()
            if chars.mean_throughput_kbps >= min_throughput_kbps
        ]

    def filter_by_range(self, max_range_km: float) -> List[RATType]:
        """Filter RATs by maximum range requirement.
        
        Args:
            max_range_km: Minimum acceptable range in km
            
        Returns:
            List of RAT types with sufficient range
        """
        return [
            rat_type for rat_type, chars in self.available_arms.items()
            if chars.max_range_km >= max_range_km
        ]

    def filter_by_infrastructure_requirement(self, require_infrastructure: bool) -> List[RATType]:
        """Filter RATs by infrastructure requirement.
        
        Args:
            require_infrastructure: True to get only infrastructure-based, False for ad-hoc
            
        Returns:
            List of RAT types matching requirement
        """
        return [
            rat_type for rat_type, chars in self.available_arms.items()
            if chars.infrastructure_required == require_infrastructure
        ]

    def get_preferred_rat_for_scenario(
        self,
        scenario: str
    ) -> Optional[RATType]:
        """Get recommended RAT for a specific first responder scenario.
        
        Args:
            scenario: Scenario type (e.g., 'tactical_team', 'wide_area_coverage', 
                                    'real_time_video', 'emergency_backup')
            
        Returns:
            Recommended RAT type or None
        """
        scenarios = {
            'tactical_team': RATType.TETRA_DMO,  # Direct mode, no infrastructure
            'wide_area_coverage': RATType.LTE,    # Wide coverage, reliable
            'real_time_video': RATType.NR_5G,     # Ultra-low latency, high bandwidth
            'emergency_backup': RATType.SATELLITE,  # Always available
            'local_coordination': RATType.NR_SIDELINK,  # D2D, fast
            'mesh_network': RATType.MANET,        # Self-organizing
            'critical_voice': RATType.TETRA_TMO,  # Mission-critical reliability
        }
        return scenarios.get(scenario)

    def __len__(self) -> int:
        """Get number of available RATs."""
        return len(self.available_arms)

    def __repr__(self) -> str:
        """String representation."""
        accessible = [r.value for r in self.get_accessible_arms()]
        return f"ArmSet(available={len(self)}, accessible={accessible})"
