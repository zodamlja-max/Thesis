# Cognitive Network Engine (CNE): Master's Thesis Project

## Overview

The **Cognitive Network Engine (CNE)** is an AI-driven Radio Access Technology (RAT) selection system designed for mission-critical hybrid network environments. It employs a **Contextual Multi-Armed Bandit (CMAB)** algorithm with LinUCB ridge regression to perform real-time intelligent network routing across heterogeneous networks including 5G, 4G LTE, TETRA, Satellite, and MANET.

## Problem Statement

Modern emergency services, railway systems, and critical infrastructure operate across fragmented network landscapes. Static handover policies fail catastrophically in extreme scenarios (high-speed trains, deep forests, urban canyons). CNE solves this by learning optimal RAT selection policies dynamically, balancing competing constraints: QoS, energy, latency, and operational protocol compliance.

## Architecture

### 1. Core AI Agent (The Brain)
- **Algorithm**: Contextual Multi-Armed Bandit (CMAB) with LinUCB
- **Learning Type**: Real-time exploration/exploitation without pre-trained models
- **Context Vector** (8-dimensional):
  - User Speed
  - Payload Type (Voice, Data/ETCS, Video)
  - RSSI (5G, 4G, TETRA)
  - Satellite Line-of-Sight (LoS)
  - Peer Distance
  - Normalized Battery Level

### 2. Action Space (6 Network Arms)
| Network | Purpose | Characteristics |
|---------|---------|-----------------|
| **5G (Commercial/FRMCS)** | High-bandwidth macro | URLLC slice at high speeds |
| **4G LTE** | Terrestrial broadband | Standard fallback |
| **TETRA TMO** | Mission-critical voice | Core/dispatch connectivity |
| **TETRA DMO** | Localized off-network | Proximity voice |
| **Satellite (NTN)** | Rural dead zones | Direct-to-device fallback |
| **MANET** | Peer-to-peer mesh | Localized video/data |

### 3. Physical Simulation Engine
2,000-step physics engine using Log-Distance Path Loss with Shadowing across **4 operational phases**:

| Phase | Steps | Scenario | Characteristics |
|-------|-------|----------|-----------------|
| **Open Highway** | 0–499 | High-speed movement | Favorable macro conditions |
| **Dense Forest** | 500–999 | Signal attenuation | 5G/4G destroyed, MANET/TETRA reliant |
| **Urban Indoor** | 1000–1499 | Indoor urban | Satellite/macro loss, battery decay |
| **High-Speed Railway** | 1500–1999 | 500 km/h train | Extreme Doppler shifts, scattering |

### 4. Multi-Objective Reward Function
Balances four competing constraints:

1. **Physics & QoS**: Maximizes PDR, minimizes latency (-100 penalty for bandwidth violations)
2. **Operational Dispatch Bias**: Penalizes P2P routing for Voice, forces TETRA TMO
3. **Energy-Awareness**: Dynamic penalty scaling with battery decay
4. **FRMCS ETCS Constraints**: Doppler penalty at >200 km/h; rewards ETCS routing (<20ms latency requirement)

## Results

| Agent | Average Reward |
|-------|-----------------|
| Legacy 3GPP Heuristic | 0.48 |
| **Cognitive AI (LinUCB)** | **7.24** |

## Repository Structure

```
Thesis/
├── README.md                          # This file
├── docs/
│   ├── THEORY.md                      # Theoretical framework & mathematics
│   ├── ARCHITECTURE.md                # System design & components
│   └── RESULTS.md                     # Benchmarking & performance analysis
├── src/
│   ├── __init__.py
│   ├── agent.py                       # LinUCB agent implementation
│   ├── environment.py                 # Physics simulation & reward engine
│   ├── config.py                      # Hyperparameters & constants
│   ├── utils.py                       # Helper functions (path loss, Doppler, etc.)
│   └── main.py                        # Entry point for simulations
├── notebooks/
│   └── cne_simulation.ipynb            # Interactive Colab simulation & visualization
├── tests/
│   ├── test_agent.py                  # Agent unit tests
│   ├── test_environment.py            # Environment validation tests
│   └── test_integration.py            # End-to-end simulation tests
├── results/
│   ├── baseline_heuristic.csv         # 3GPP legacy results
│   └── linucb_performance.csv         # AI agent results
├── requirements.txt                   # Python dependencies
├── setup.py                           # Package installation
└── IMPLEMENTATION_ROADMAP.md          # Next steps & milestones

```

## Quick Start

### Installation

```bash
cd Thesis
pip install -r requirements.txt
```

### Run Simulation

```bash
python src/main.py
```

### Run Tests

```bash
pytest tests/
```

## Implementation Roadmap

### Phase 1: Code Modularization (In Progress)
- [x] Document theoretical framework
- [ ] Refactor Colab script into agent.py, environment.py, main.py
- [ ] Implement LinUCB algorithm with ridge regression
- [ ] Build physics engine (path loss, Doppler, shadowing)

### Phase 2: Mobility Models (Planned)
- [ ] Replace random generation with telecommunications models
  - 1D Constant Velocity (railway phase)
  - Gauss-Markov (forest phase)
  - Random Waypoint (urban indoor)
  - Highway Mobility (open highway)

### Phase 3: Hyperparameter Tuning (Planned)
- [ ] Automated Grid Search
- [ ] Justify reward weights ($w_1, w_2, w_3, w_4$)
- [ ] Optimize exploration radius ($\alpha$)
- [ ] Statistical significance testing

### Phase 4: Academic Publication (Final)
- [ ] Clean documentation & paper-ready code
- [ ] Reproducibility scripts
- [ ] Extended benchmarking
- [ ] Submission to IEEE/ACM

## Key Concepts

### LinUCB Algorithm
```
For each round t:
  1. Receive context x_t
  2. For each arm a:
     - Compute UCB = μ̂_a(x_t) + α√(x_t^T A_a^{-1} x_t)
  3. Select arm with highest UCB
  4. Observe reward r_t
  5. Update A_a and b_a matrices (ridge regression)
```

### Context Vector Dimensions
- **User Speed**: Current velocity (0–500 km/h)
- **Payload Type**: Categorical {Voice, Data/ETCS, Video}
- **RSSI Signals**: Received signal strength (5G, 4G, TETRA) in dBm
- **Satellite LoS**: Boolean (clear sky visible)
- **Peer Distance**: Distance to nearest peer in MANET
- **Battery Level**: Normalized 0–1 scale

## Contact

**Author**: Zoran Damljanovic  
**GitHub**: [ZoranDamljanovic](https://github.com/ZoranDamljanovic)

---

**Last Updated**: August 2026  
**License**: MIT
