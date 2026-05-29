"""Example: Demonstrating RAT selection based on different signal conditions.

This example shows how the SC-CMAB can observe different signal strengths
for each RAT and make context-dependent selection decisions.
"""

import numpy as np
from src.core.signal_strength import MultiRATSignalSimulator, RATType
from src.core.signal_monitoring import SignalMonitor


def simulate_scenario_1_urban_area():
    """Scenario 1: Urban area with good infrastructure coverage.
    
    All infrastructure RATs (TETRA-TMO, LTE, 5G) are available.
    Ad-hoc RATs (TETRA-DMO, NR-SideLink, MANET) have weaker signals.
    """
    print("\n" + "#"*90)
    print("SCENARIO 1: URBAN AREA - Infrastructure Available")
    print("#"*90)
    
    monitor = SignalMonitor(window_size=5)
    
    # Define distances: infrastructure is close, ad-hoc is far
    distances = {
        RATType.TETRA_TMO: 1500,      # 1.5 km to base station
        RATType.TETRA_DMO: 5000,      # 5 km to nearest peer (weak)
        RATType.LTE: 2000,             # 2 km to LTE cell
        RATType.NR_5G: 1000,          # 1 km to 5G node (very close)
        RATType.NR_SIDELINK: 3000,    # 3 km to nearest device (weak)
        RATType.SATELLITE: 38000,     # Always far
        RATType.MANET: 2000,          # 2 km to mesh network
    }
    
    # Update measurements
    for _ in range(5):
        monitor.update_signal_measurements(distances)
    
    monitor.print_signal_summary()
    ranking = monitor.get_rat_ranking_by_signal()
    print("\nRecommendation: Select", ranking[0][0].value, "(best signal)")


def simulate_scenario_2_no_infrastructure():
    """Scenario 2: Infrastructure down, only ad-hoc networks available.
    
    TETRA-TMO and LTE signals too weak. Must use peer-to-peer RATs.
    """
    print("\n" + "#"*90)
    print("SCENARIO 2: INFRASTRUCTURE DOWN - Ad-hoc Only")
    print("#"*90)
    
    monitor = SignalMonitor(window_size=5)
    
    # All infrastructure too far (out of coverage)
    distances = {
        RATType.TETRA_TMO: 50000,     # Out of range
        RATType.TETRA_DMO: 1000,      # 1 km to team member (good)
        RATType.LTE: 40000,            # Out of coverage
        RATType.NR_5G: 100000,        # Not deployed
        RATType.NR_SIDELINK: 800,     # 800 m to nearby device (good)
        RATType.SATELLITE: 38000,     # Always available but high latency
        RATType.MANET: 500,            # 500 m to mesh node (excellent)
    }
    
    for _ in range(5):
        monitor.update_signal_measurements(distances)
    
    monitor.print_signal_summary()
    ranking = monitor.get_rat_ranking_by_signal()
    print("\nRecommendation: Select", ranking[0][0].value, "(best available ad-hoc)")


def simulate_scenario_3_moving_vehicle():
    """Scenario 3: Moving vehicle - signals change over time.
    
    As vehicle moves, different RATs become available at different times.
    """
    print("\n" + "#"*90)
    print("SCENARIO 3: MOVING VEHICLE - Dynamic Signal Changes")
    print("#"*90)
    
    monitor = SignalMonitor(window_size=10)
    
    # Simulate 10 time steps as vehicle moves
    print("\nTracking signal strength as vehicle moves...\n")
    
    for timestep in range(10):
        # As vehicle moves, distances change
        base_distance = 1000 + timestep * 500  # Moving away from base stations
        
        distances = {
            RATType.TETRA_TMO: base_distance,
            RATType.TETRA_DMO: 3000 - timestep * 200,  # Getting closer to team
            RATType.LTE: base_distance + 1000,
            RATType.NR_5G: base_distance + 2000,
            RATType.NR_SIDELINK: 2000 - timestep * 100,
            RATType.SATELLITE: 38000,
            RATType.MANET: 1500 - timestep * 50,
        }
        
        measurements = monitor.update_signal_measurements(distances)
        
        if timestep in [0, 5, 9]:  # Print at key points
            print(f"\n--- Timestep {timestep}: Vehicle at {base_distance:.0f}m from base ---")
            ranking = monitor.get_rat_ranking_by_signal()
            print(f"Best RAT: {ranking[0][0].value} ({ranking[0][1]:.1f} dBm)")
            print(f"Accessible RATs: {', '.join([r.value for r in monitor.get_accessible_rats()])}")
    
    print("\n" + "-"*90)
    print("Final signal summary after movement:")
    monitor.print_signal_summary()


def simulate_scenario_4_tactical_team():
    """Scenario 4: Tactical team in buildings (LOS/NLOS conditions vary).
    
    Building penetration causes different RATs to fade differently.
    """
    print("\n" + "#"*90)
    print("SCENARIO 4: TACTICAL TEAM IN BUILDINGS - LOS/NLOS Variations")
    print("#"*90)
    
    monitor = SignalMonitor(window_size=5)
    
    # Fixed distances but varying LOS conditions
    distances = {
        RATType.TETRA_TMO: 2000,
        RATType.TETRA_DMO: 1500,
        RATType.LTE: 2500,
        RATType.NR_5G: 3000,
        RATType.NR_SIDELINK: 800,
        RATType.SATELLITE: 38000,
        RATType.MANET: 1000,
    }
    
    # LOS conditions: lower frequency (TETRA) penetrates better than high frequency (5G)
    los_conditions = {
        RATType.TETRA_TMO: True,      # Penetrates well
        RATType.TETRA_DMO: True,      # Peer-to-peer, often has LOS
        RATType.LTE: True,             # Decent building penetration
        RATType.NR_5G: False,          # High frequency, blocked by buildings
        RATType.NR_SIDELINK: False,    # Also high frequency
        RATType.SATELLITE: True,       # Always has LOS
        RATType.MANET: True,           # Depends on mesh topology
    }
    
    # Simulate measurements inside building
    for _ in range(5):
        monitor.update_signal_measurements(distances, los_conditions)
    
    monitor.print_signal_summary()
    ranking = monitor.get_rat_ranking_by_signal()
    print("\nNote: TETRA signals stronger due to building penetration despite high frequency.")
    print("Recommendation: Select", ranking[0][0].value, "(best indoors)")


def simulate_scenario_5_high_speed_mobility():
    """Scenario 5: High-speed vehicle (Doppler effects, fast fading).
    
    Shows how signal variability increases at high speeds.
    """
    print("\n" + "#"*90)
    print("SCENARIO 5: HIGH-SPEED VEHICLE - Doppler & Fast Fading")
    print("#"*90)
    
    monitor = SignalMonitor(window_size=15)
    
    print("\nSimulating high-speed vehicle with rapid signal changes...\n")
    
    # High-speed scenario with more frequent measurements
    for timestep in range(15):
        # Rapid distance changes (high speed)
        distances = {
            RATType.TETRA_TMO: 3000 + np.random.normal(0, 500),
            RATType.TETRA_DMO: 8000 + np.random.normal(0, 1000),  # Out of DMO range
            RATType.LTE: 2000 + np.random.normal(0, 300),
            RATType.NR_5G: 4000 + np.random.normal(0, 500),
            RATType.NR_SIDELINK: 10000 + np.random.normal(0, 1000),  # Out of range
            RATType.SATELLITE: 38000,
            RATType.MANET: 6000 + np.random.normal(0, 800),
        }
        
        measurements = monitor.update_signal_measurements(distances)
    
    # Analyze signal variability
    print("Signal Variability at High Speed:\n")
    for rat_type in RATType:
        stats = monitor.get_signal_statistics(rat_type)
        if stats['available']:
            variability = (stats['std_rsrp'] / abs(stats['mean_rsrp'])) if stats['mean_rsrp'] != 0 else 0
            print(f"{rat_type.value:<20} Mean: {stats['mean_rsrp']:>8.1f} dBm, "
                  f"Std: {stats['std_rsrp']:>6.1f} dBm, Variability: {variability:>6.1%}")
    
    monitor.print_signal_summary()


if __name__ == "__main__":
    print("\n" + "="*90)
    print("SC-CMAB SIGNAL STRENGTH SIMULATION FOR 7 RATs")
    print("Demonstrating how signal variations drive RAT selection decisions")
    print("="*90)
    
    simulate_scenario_1_urban_area()
    simulate_scenario_2_no_infrastructure()
    simulate_scenario_3_moving_vehicle()
    simulate_scenario_4_tactical_team()
    simulate_scenario_5_high_speed_mobility()
    
    print("\n" + "="*90)
    print("SIMULATION COMPLETE")
    print("="*90)
    print("\nKey Insights:")
    print("1. Signal strength varies by distance, frequency, and propagation conditions")
    print("2. Each RAT has unique signal characteristics (path loss exponent, fading model)")
    print("3. SC-CMAB observes all RAT signals and selects optimal one for current context")
    print("4. Safety constraints ensure selected RAT meets latency/reliability requirements")
    print("5. Real measurements show which RATs to prefer in different scenarios")
    print("="*90 + "\n")
