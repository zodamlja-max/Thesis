"""Radio Access Technology (RAT) arms definition for SC-CMAB.

This module defines the available arms (RATs) in the multi-armed bandit problem.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class RATType(Enum):
    """Enumeration of Radio Access Technologies."""
    LMR = "LMR"          # Land Mobile Radio
    LTE = "LTE"          # Long-Term Evolution
    NR_5G = "5G"         # 5G New Radio
    SATELLITE = "SAT"    # Satellite Communication
    WIFI = "WiFi"        # WiFi (802.11)
    EMERGENCY = "EMERG"  # Emergency/backup network


@dataclass
class RATCharacteristics:
    """Intrinsic characteristics of a RAT arm.
    
    Attributes:
        name: Human-readable RAT name
        rat_type: Type of RAT
        mean_throughput_mbps: Expected mean throughput (Mbps)
        throughput_variance: Variance in throughput
        mean_latency_ms: Expected mean latency (ms)
        latency_variance: Variance in latency
        signal_range_m: Typical transmission range (meters)
        frequency_band_mhz: Center frequency (MHz)
        bandwidth_mhz: Channel bandwidth (MHz)
        power_consumption_w: Average power consumption (Watts)
        availability_percentage: Historical availability (0-100%)
        cost_per_gb: Cost per GB (0 for unlimited)
        reliability: Estimated packet delivery ratio (0-1)
        jitter_ms: Average jitter (ms)
    """
    name: str
    rat_type: RATType
    mean_throughput_mbps: float
    throughput_variance: float
    mean_latency_ms: float
    latency_variance: float
    signal_range_m: float
    frequency_band_mhz: float
    bandwidth_mhz: float
    power_consumption_w: float
    availability_percentage: float
    cost_per_gb: float = 0.0
    reliability: float = 0.99
    jitter_ms: float = 10.0
    discovery_required: bool = True  # Whether RAT needs scanning/discovery


class ArmSet:
    """Set of available RAT arms for SC-CMAB.
    
    Manages the collection of available Radio Access Technologies and provides
    methods to query and filter arms based on availability and characteristics.
    """

    # Predefined RAT profiles
    PREDEFINED_RATS = {
        RATType.LMR: RATCharacteristics(
            name="Land Mobile Radio",
            rat_type=RATType.LMR,
            mean_throughput_mbps=0.5,
            throughput_variance=0.05,
            mean_latency_ms=50.0,
            latency_variance=10.0,
            signal_range_m=50000,
            frequency_band_mhz=700,
            bandwidth_mhz=12.5,
            power_consumption_w=2.0,
            availability_percentage=99.5,
            reliability=0.99,
            jitter_ms=5.0,
            discovery_required=False
        ),
        RATType.LTE: RATCharacteristics(
            name="LTE (4G)",
            rat_type=RATType.LTE,
            mean_throughput_mbps=50.0,
            throughput_variance=100.0,
            mean_latency_ms=50.0,
            latency_variance=25.0,
            signal_range_m=35000,
            frequency_band_mhz=1800,
            bandwidth_mhz=20.0,
            power_consumption_w=3.5,
            availability_percentage=98.5,
            reliability=0.98,
            jitter_ms=15.0,
            cost_per_gb=0.0,
            discovery_required=False
        ),
        RATType.NR_5G: RATCharacteristics(
            name="5G NR",
            rat_type=RATType.NR_5G,
            mean_throughput_mbps=500.0,
            throughput_variance=1000.0,
            mean_latency_ms=10.0,
            latency_variance=5.0,
            signal_range_m=2000,
            frequency_band_mhz=3500,
            bandwidth_mhz=100.0,
            power_consumption_w=4.0,
            availability_percentage=95.0,
            reliability=0.97,
            jitter_ms=2.0,
            discovery_required=False
        ),
        RATType.SATELLITE: RATCharacteristics(
            name="Satellite",
            rat_type=RATType.SATELLITE,
            mean_throughput_mbps=10.0,
            throughput_variance=5.0,
            mean_latency_ms=600.0,
            latency_variance=100.0,
            signal_range_m=float('inf'),
            frequency_band_mhz=2000,
            bandwidth_mhz=50.0,
            power_consumption_w=2.0,
            availability_percentage=99.0,
            reliability=0.99,
            jitter_ms=50.0,
            cost_per_gb=10.0,
            discovery_required=False
        ),
        RATType.WIFI: RATCharacteristics(
            name="WiFi (802.11)",
            rat_type=RATType.WIFI,
            mean_throughput_mbps=100.0,
            throughput_variance=200.0,
            mean_latency_ms=30.0,
            latency_variance=20.0,
            signal_range_m=500,
            frequency_band_mhz=2400,
            bandwidth_mhz=20.0,
            power_consumption_w=2.5,
            availability_percentage=80.0,
            reliability=0.95,
            jitter_ms=10.0,
            discovery_required=True
        ),
        RATType.EMERGENCY: RATCharacteristics(
            name="Emergency Network",
            rat_type=RATType.EMERGENCY,
            mean_throughput_mbps=1.0,
            throughput_variance=0.5,
            mean_latency_ms=100.0,
            latency_variance=50.0,
            signal_range_m=100000,
            frequency_band_mhz=800,
            bandwidth_mhz=6.25,
            power_consumption_w=1.0,
            availability_percentage=99.9,
            reliability=0.999,
            jitter_ms=20.0,
            discovery_required=False
        )
    }

    def __init__(self):
        """Initialize arm set."""
        self.available_arms: Dict[RATType, RATCharacteristics] = {}
        self.accessible_arms: Dict[RATType, bool] = {}  # Accessibility at time t
        logger.info(f"ArmSet initialized with {len(self.PREDEFINED_RATS)} RATs")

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

    def __len__(self) -> int:
        """Get number of available RATs."""
        return len(self.available_arms)

    def __repr__(self) -> str:
        """String representation."""
        accessible = [r.value for r in self.get_accessible_arms()]
        return f"ArmSet(available={len(self)}, accessible={accessible})"
