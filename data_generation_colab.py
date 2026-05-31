import os
import sys
import shutil
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List
from google.colab import files

# 1. Setup Mock Infrastructure
os.makedirs('src/data', exist_ok=True)
for init_file in ['src/__init__.py', 'src/data/__init__.py']:
    open(init_file, 'a').close()

@dataclass
class Sample:
    # Original fields
    timestamp: str = "2023-10-01 12:00:00"
    scenario: str = "Urban"
    user_speed_kmh: float = 30.0
    latitude: float = 0.0
    longitude: float = 0.0
    battery_level: float = 80.0
    
    # Network Signal Strength (RSRP in dBm)
    rsrp_tetra_tmo: float = -90.0
    rsrp_tetra_dmo: float = -95.0
    rsrp_lte: float = -80.0
    rsrp_5g: float = -75.0
    rsrp_nr_sidelink: float = -85.0
    rsrp_satellite: float = -110.0
    rsrp_manet: float = -100.0
    
    # Throughput (kbps)
    throughput_tetra_tmo: float = 10.0
    throughput_lte: float = 50000.0
    throughput_5g: float = 200000.0
    
    # Latency (ms)
    latency_tetra_tmo: float = 100.0
    latency_tetra_dmo: float = 150.0
    latency_5g: float = 10.0
    latency_satellite: float = 25.0  # Updated for LEO
    
    # Reliability (0-1)
    reliability_tetra_tmo: float = 0.99
    reliability_tetra_dmo: float = 0.95
    reliability_lte: float = 0.98
    reliability_5g: float = 0.97
    
    # Selection & Reward
    selected_rat: str = "5G"
    reward: float = 0.85
    
    # ============ SATELLITE-SPECIFIC PARAMETERS (LEO) ============
    
    # LEO Satellite Constellation Info
    satellite_constellation_type: str = "LEO"  # LEO, MEO, GEO
    satellite_altitude_km: float = 550.0  # LEO typical altitude (400-2000 km)
    satellite_orbital_period_min: float = 94.0  # Minutes (LEO ~90-120 min)
    satellite_visible: bool = True  # Line-of-sight to satellite
    satellite_elevation_angle: float = 45.0  # degrees (0-90, elevation above horizon)
    satellite_azimuth_angle: float = 180.0  # degrees (0-360, compass direction)
    satellite_slant_range_km: float = 780.0  # Distance from user to satellite (km)
    
    # LEO-Specific Channel Characteristics
    doppler_shift_hz: float = 0.0  # Doppler frequency shift (Hz)
    rain_attenuation_db: float = 0.0  # Rain fade impact (dB)
    atmospheric_attenuation_db: float = 0.5  # Clear-sky attenuation (dB)
    path_loss_db: float = 160.0  # Total path loss (dB)
    
    # LEO Coverage & Visibility
    time_to_next_satellite_visible_sec: float = 0.0  # Seconds until next satellite in view
    satellite_handover_imminent: bool = False  # Handover within next 30 seconds
    satellite_visibility_duration_sec: float = 600.0  # Duration of current pass (typically 5-15 min)
    satellite_passes_today: int = 4  # Number of visible passes per day
    
    # LEO Network Quality Indicators
    sat_jitter_ms: float = 5.0  # Packet delay variation (ms)
    sat_packet_loss_percent: float = 0.1  # Packet loss rate (%)
    sat_doppler_compensation_enabled: bool = True  # Doppler correction active
    
    # Mission-Critical Parameters
    is_emergency_call: bool = False  # Emergency communication flag
    sla_latency_target_ms: float = 100.0  # SLA requirement (ms)
    sla_reliability_target: float = 0.99  # SLA requirement (reliability)
    power_consumption_w: float = 2.5  # Power draw for satellite link (Watts)
    
    # Multi-RAT Selection Context
    available_rats: List[str] = field(default_factory=lambda: ["TETRA_TMO", "LTE", "5G", "Satellite", "MANET"])
    rat_coverage_status: str = "Mixed"  # "Full", "Partial", "None"


class LEOSatelliteModel:
    """Models LEO satellite characteristics for realistic dataset generation"""
    
    def __init__(self):
        # Common LEO constellations
        self.constellations = {
            "Starlink": {"altitude": 550, "orbital_period": 94, "coverage_gap": 30},
            "OneWeb": {"altitude": 1200, "orbital_period": 116, "coverage_gap": 45},
            "Kuiper": {"altitude": 590, "orbital_period": 95, "coverage_gap": 35},
            "Iridium": {"altitude": 780, "orbital_period": 100, "coverage_gap": 60},
        }
        
        # LEO-specific path loss model: 10*log10((4*pi*d/wavelength)^2)
        # Frequency ~20 GHz for Starlink (Ka-band)
        self.frequency_ghz = 20.0
        self.free_space_loss_reference = 208.8  # dB at 1 km
    
    def calculate_elevation_angle(self, user_lat, user_lon, sat_lat, sat_lon):
        """
        Simplified elevation angle calculation.
        In production, use proper spherical trigonometry.
        """
        # For simplicity, generate realistic elevation angles
        # Higher elevation = better link quality
        return np.clip(np.random.normal(45, 25), 5, 85)
    
    def calculate_path_loss(self, slant_range_km):
        """Calculate free-space path loss"""
        # Path Loss (dB) = 20*log10(d) + 20*log10(f) + 20*log10(4*pi/c)
        path_loss = self.free_space_loss_reference + 20 * np.log10(slant_range_km / 1000.0)
        return path_loss
    
    def calculate_doppler_shift(self, satellite_velocity_kmps=7.5, elevation_angle=45):
        """
        Calculate Doppler frequency shift for LEO satellite.
        Typical LEO velocity: 7.5 km/s
        """
        # Doppler = -f0 * v_radial / c
        # Max Doppler occurs at horizon crossing
        velocity_component = satellite_velocity_kmps * np.cos(np.radians(elevation_angle))
        doppler = -self.frequency_ghz * 1e9 * velocity_component / 299792.458
        return doppler
    
    def calculate_latency(self, slant_range_km):
        """Calculate signal propagation latency (speed of light delays)"""
        speed_of_light_km_per_ms = 299.792  # km/ms
        return slant_range_km / speed_of_light_km_per_ms
    
    def get_rain_attenuation(self, elevation_angle, rain_rate_mm_hr=0):
        """
        Estimate rain attenuation at Ka-band (20 GHz).
        At high elevation angles, rain impact is reduced.
        """
        if elevation_angle < 10:
            return 3.0 * rain_rate_mm_hr  # High attenuation at low elevation
        elif elevation_angle < 30:
            return 1.5 * rain_rate_mm_hr
        else:
            return 0.5 * rain_rate_mm_hr  # Lower attenuation at high elevation


class DatasetGenerator:
    SCENARIOS = {"Urban": {}, "Rural": {}, "Highway": {}, "Indoor": {}, "Mountainous": {}}
    
    def __init__(self, random_seed=42):
        np.random.seed(random_seed)
        self.leo_model = LEOSatelliteModel()
    
    def generate_leo_satellite_sample(self, scenario, user_lat, user_lon):
        """Generate realistic LEO satellite parameters for a sample"""
        
        # Random satellite constellation
        constellation_name = np.random.choice(list(self.leo_model.constellations.keys()))
        constellation = self.leo_model.constellations[constellation_name]
        
        # Elevation angle strongly affects link quality
        elevation_angle = np.random.normal(45, 20)
        elevation_angle = np.clip(elevation_angle, 5, 85)
        
        # Visibility: elevation angle > 10 degrees is typically required
        satellite_visible = elevation_angle > 10
        
        # Slant range calculation (simplified)
        # d = sqrt(R^2 + r^2 - 2*R*r*cos(zenith_angle))
        # where R = Earth radius (6371 km), r = altitude, zenith_angle = 90 - elevation
        earth_radius = 6371
        altitude = constellation["altitude"]
        zenith_angle = np.radians(90 - elevation_angle)
        slant_range = np.sqrt(
            earth_radius**2 + altitude**2 - 
            2 * earth_radius * altitude * np.cos(zenith_angle)
        )
        
        # Path loss
        path_loss = self.leo_model.calculate_path_loss(slant_range)
        
        # RSRP (Reference Signal Received Power)
        # Typical satellite transmit power: 8-12 dBW, gain ~17 dBi
        transmit_power_dbm = 38.0  # +8 dBW = +38 dBm
        antenna_gain_db = 17.0
        rsrp = transmit_power_dbm + antenna_gain_db - path_loss
        
        # Atmospheric attenuation
        atmospheric_loss = 0.5 if elevation_angle > 30 else 1.5
        rsrp -= atmospheric_loss
        
        # Rain attenuation (stochastic, depends on weather)
        rain_rate = np.random.exponential(2.0)  # mm/hr
        rain_atten = self.leo_model.get_rain_attenuation(elevation_angle, rain_rate)
        rsrp -= rain_atten
        
        # Latency from slant range
        latency = self.leo_model.calculate_latency(slant_range)
        
        # Add atmospheric delay (~2 ms for ionosphere/troposphere)
        ionospheric_delay = 2.0
        total_latency = latency + ionospheric_delay
        
        # Doppler shift
        doppler = self.leo_model.calculate_doppler_shift(elevation_angle=elevation_angle)
        
        # Jitter and packet loss (LEO specific)
        jitter = np.random.uniform(2, 8)
        packet_loss = np.random.uniform(0.05, 0.5)
        
        # Visibility duration (typical LEO pass: 5-15 minutes)
        visibility_duration = np.random.uniform(300, 900)  # seconds
        
        # Time until next visible satellite (depends on orbital mechanics)
        if satellite_visible:
            time_to_next = np.random.uniform(600, 3600)  # 10 min to 1 hour
        else:
            time_to_next = np.random.uniform(60, 600)  # 1 to 10 minutes
        
        # Handover prediction (within 30 seconds of pass ending)
        handover_imminent = visibility_duration < 30
        
        # Reliability (affected by elevation angle and weather)
        base_reliability = 0.95 if elevation_angle > 30 else 0.85
        reliability = base_reliability * (1 - packet_loss / 100.0)
        
        # Satellite passes per day (LEO constellation dependent)
        passes_per_day = np.random.randint(2, 6)
        
        return {
            "satellite_constellation_type": "LEO",
            "satellite_constellation_name": constellation_name,
            "satellite_altitude_km": float(altitude),
            "satellite_orbital_period_min": float(constellation["orbital_period"]),
            "satellite_visible": satellite_visible,
            "satellite_elevation_angle": float(elevation_angle),
            "satellite_azimuth_angle": float(np.random.uniform(0, 360)),
            "satellite_slant_range_km": float(slant_range),
            "doppler_shift_hz": float(doppler),
            "rain_attenuation_db": float(rain_atten),
            "atmospheric_attenuation_db": float(atmospheric_loss),
            "path_loss_db": float(path_loss),
            "time_to_next_satellite_visible_sec": float(time_to_next),
            "satellite_handover_imminent": handover_imminent,
            "satellite_visibility_duration_sec": float(visibility_duration),
            "satellite_passes_today": passes_per_day,
            "sat_jitter_ms": float(jitter),
            "sat_packet_loss_percent": float(packet_loss),
            "sat_doppler_compensation_enabled": True,
            "rsrp_satellite": float(rsrp),
            "latency_satellite": float(total_latency),
        }
    
    def generate_sample(self, scenario_idx):
        """Generate a single sample with all fields"""
        scenario = list(self.SCENARIOS.keys())[scenario_idx % len(self.SCENARIOS)]
        
        # Random geographic location
        user_lat = np.random.uniform(-60, 60)
        user_lon = np.random.uniform(-180, 180)
        
        # Generate LEO satellite parameters
        leo_params = self.generate_leo_satellite_sample(scenario, user_lat, user_lon)
        
        # Determine if satellite should be selected (based on other RAT availability)
        available_rats = ["TETRA_TMO", "LTE", "5G", "Satellite", "MANET"]
        
        # Scenario-dependent RAT availability
        if scenario == "Urban":
            available_rats = ["TETRA_TMO", "LTE", "5G", "MANET"]  # No satellite in city usually
            selected_rat = np.random.choice(["LTE", "5G"])
        elif scenario == "Rural":
            available_rats = ["TETRA_TMO", "LTE", "Satellite"]
            selected_rat = "Satellite" if leo_params["satellite_visible"] else "TETRA_TMO"
        elif scenario == "Highway":
            available_rats = ["TETRA_TMO", "LTE", "5G"]
            selected_rat = np.random.choice(["LTE", "5G"])
        elif scenario == "Indoor":
            available_rats = ["TETRA_TMO"]  # Indoor only has TETRA
            selected_rat = "TETRA_TMO"
        else:  # Mountainous
            available_rats = ["TETRA_TMO", "Satellite"]
            selected_rat = "Satellite" if leo_params["satellite_visible"] else "TETRA_TMO"
        
        # Calculate reward based on selected RAT
        if selected_rat == "Satellite" and leo_params["satellite_visible"]:
            reward = 0.80 + 0.15 * (leo_params["satellite_elevation_angle"] / 90)
        elif selected_rat == "5G":
            reward = 0.90
        elif selected_rat == "LTE":
            reward = 0.75
        else:
            reward = 0.60
        
        # Build complete sample
        sample = Sample(
            timestamp=f"2023-10-01 {np.random.randint(0, 24):02d}:{np.random.randint(0, 60):02d}:00",
            scenario=scenario,
            user_speed_kmh=np.random.uniform(0, 120),
            latitude=user_lat,
            longitude=user_lon,
            battery_level=np.random.uniform(20, 100),
            rsrp_tetra_tmo=np.random.normal(-90, 10),
            rsrp_tetra_dmo=np.random.normal(-95, 10),
            rsrp_lte=np.random.normal(-80, 15),
            rsrp_5g=np.random.normal(-75, 15),
            rsrp_nr_sidelink=np.random.normal(-85, 12),
            rsrp_satellite=leo_params["rsrp_satellite"],
            rsrp_manet=np.random.normal(-100, 20),
            throughput_tetra_tmo=10.0,
            throughput_lte=np.random.uniform(10000, 100000),
            throughput_5g=np.random.uniform(100000, 500000),
            latency_tetra_tmo=np.random.uniform(80, 150),
            latency_tetra_dmo=np.random.uniform(120, 200),
            latency_5g=np.random.uniform(5, 20),
            latency_satellite=leo_params["latency_satellite"],
            reliability_tetra_tmo=0.99,
            reliability_tetra_dmo=0.95,
            reliability_lte=0.98,
            reliability_5g=0.97,
            selected_rat=selected_rat,
            reward=reward,
            satellite_constellation_type="LEO",
            satellite_altitude_km=leo_params["satellite_altitude_km"],
            satellite_orbital_period_min=leo_params["satellite_orbital_period_min"],
            satellite_visible=leo_params["satellite_visible"],
            satellite_elevation_angle=leo_params["satellite_elevation_angle"],
            satellite_azimuth_angle=leo_params["satellite_azimuth_angle"],
            satellite_slant_range_km=leo_params["satellite_slant_range_km"],
            doppler_shift_hz=leo_params["doppler_shift_hz"],
            rain_attenuation_db=leo_params["rain_attenuation_db"],
            atmospheric_attenuation_db=leo_params["atmospheric_attenuation_db"],
            path_loss_db=leo_params["path_loss_db"],
            time_to_next_satellite_visible_sec=leo_params["time_to_next_satellite_visible_sec"],
            satellite_handover_imminent=leo_params["satellite_handover_imminent"],
            satellite_visibility_duration_sec=leo_params["satellite_visibility_duration_sec"],
            satellite_passes_today=leo_params["satellite_passes_today"],
            sat_jitter_ms=leo_params["sat_jitter_ms"],
            sat_packet_loss_percent=leo_params["sat_packet_loss_percent"],
            sat_doppler_compensation_enabled=leo_params["sat_doppler_compensation_enabled"],
            is_emergency_call=np.random.choice([True, False], p=[0.1, 0.9]),
            sla_latency_target_ms=100.0,
            sla_reliability_target=0.99,
            power_consumption_w=2.5 if selected_rat == "Satellite" else 1.5,
            available_rats=available_rats,
            rat_coverage_status=np.random.choice(["Full", "Partial", "None"]),
        )
        
        return sample
    
    def generate_dataset(self, num_samples=1000):
        """Generate complete dataset with LEO satellite parameters"""
        return [self.generate_sample(i) for i in range(num_samples)]


# 2. Define Generation Logic
def run_pipeline():
    abs_data_path = '/content/data'
    os.makedirs(abs_data_path, exist_ok=True)

    generator = DatasetGenerator(random_seed=42)
    dataset = generator.generate_dataset(num_samples=10000)
    
    # Convert to DataFrame
    df_full = pd.DataFrame([vars(s) for s in dataset])

    # Save Full Dataset
    full_path = f"{abs_data_path}/sc_cmab_dataset_leo_satellite_10k.csv"
    df_full.to_csv(full_path, index=False)
    print(f"✅ Full dataset saved: {full_path}")

    # Train/Test Split (80/20)
    train_df = df_full.sample(frac=0.8, random_state=42)
    test_df = df_full.drop(train_df.index)

    train_path = f"{abs_data_path}/sc_cmab_train_leo_satellite_8k.csv"
    test_path = f"{abs_data_path}/sc_cmab_test_leo_satellite_2k.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"✅ Train set saved: {train_path}")
    print(f"✅ Test set saved: {test_path}")

    # Satellite-Specific Validation Set
    satellite_df = df_full[df_full['selected_rat'] == 'Satellite']
    satellite_path = f"{abs_data_path}/sc_cmab_validation_satellite_only.csv"
    satellite_df.to_csv(satellite_path, index=False)
    print(f"✅ Satellite validation set saved: {satellite_path} ({len(satellite_df)} samples)")

    # Rural Scenario Set (where satellite is most relevant)
    rural_df = df_full[df_full['scenario'] == 'Rural']
    rural_path = f"{abs_data_path}/sc_cmab_validation_rural_leo.csv"
    rural_df.to_csv(rural_path, index=False)
    print(f"✅ Rural LEO scenario set saved: {rural_path} ({len(rural_df)} samples)")

    # Mountainous Scenario Set (emergency responder use case)
    mountainous_df = df_full[df_full['scenario'] == 'Mountainous']
    mountainous_path = f"{abs_data_path}/sc_cmab_validation_mountainous_leo.csv"
    mountainous_df.to_csv(mountainous_path, index=False)
    print(f"✅ Mountainous LEO scenario set saved: {mountainous_path} ({len(mountainous_df)} samples)")

    # Dataset statistics
    print("\n📊 Dataset Statistics:")
    print(f"Total samples: {len(df_full)}")
    print(f"Satellite visible samples: {len(df_full[df_full['satellite_visible']])} ({100*len(df_full[df_full['satellite_visible']])/len(df_full):.1f}%)")
    print(f"Satellite selected: {len(satellite_df)} ({100*len(satellite_df)/len(df_full):.1f}%)")
    print(f"Average satellite latency: {df_full['latency_satellite'].mean():.2f} ms")
    print(f"Average satellite elevation angle: {df_full['satellite_elevation_angle'].mean():.1f}°")

    print(f"\n📁 All files created in {abs_data_path}. Starting downloads...\n")

    # 3. Trigger Downloads
    for f_path in [full_path, train_path, test_path, satellite_path, rural_path, mountainous_path]:
        if os.path.exists(f_path):
            print(f"⬇️  Downloading {os.path.basename(f_path)}...")
            files.download(f_path)


if __name__ == '__main__':
    run_pipeline()
