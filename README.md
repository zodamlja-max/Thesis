# AI Wireless Network Selection for First Responders: Safety-Constrained CMAB

## Project Overview

This thesis project develops a mathematically rigorous AI system for mission-critical Radio Access Technology (RAT) selection. The system is formulated as a **Safety-Constrained Contextual Multi-Armed Bandit (SC-CMAB)** problem, specifically designed for first responders who require:

- **Guaranteed latency bounds** (20-300 ms depending on application)
- **High availability** (99%+ connection continuity)
- **Reliable decision-making** even under incomplete information
- **Formal safety verification** via mathematical certificates
- **Support for 7 diverse RATs**: TETRA TMO/DMO, LTE, 5G, NR-Sidelink, Satellite, MANET

## Supported Radio Access Technologies

### Infrastructure-Based (Network Mode)
1. **TETRA TMO** - Mission-critical voice, regional coverage, 50-100ms latency
2. **LTE** - Broadband data, wide coverage, 30-100ms latency
3. **5G NR** - Ultra-low latency, high throughput, 1-10ms latency (when available)
4. **Satellite** - Global coverage, high cost, 500-700ms latency (last resort)

### Infrastructure-Independent (Ad-hoc/P2P Mode)
1. **TETRA DMO** - Direct mode, tactical teams, 20-50ms latency, ~3km range
2. **NR-Sidelink** - 5G device-to-device, 5-50ms latency, ~1km range
3. **MANET** - Self-organizing mesh network, 50-200ms latency, variable range

## Key Innovation: Safety-Constrained CMAB

### Traditional MAB vs. SC-CMAB

**Standard Multi-Armed Bandit**: Maximizes reward through exploration-exploitation.
```
max E[Reward] subject to A_t feasible
```

**Safety-Constrained CMAB**: Maximizes reward **while maintaining safety**.
```
max E[Reward] subject to:
  - A_t^safe = {a : g_a(x_t) ≤ 0}  (hard safety)
  - CVaR_{1-α}[g_a(x_t)] ≤ 0         (probabilistic safety)
  - A_t^safe ≠ ∅                     (at least one safe action exists)
```

### The Three Pillars

1. **Context Vector (x_t)**: Captures the environment
   - User speed, signal strength, interference, congestion
   - Location, time, battery level, latency history

2. **Arms (A)**: Available RATs
   - 7 carefully characterized first responder RATs
   - Each with latency, throughput, coverage, reliability profiles
   - Both infrastructure-dependent and infrastructure-independent options

3. **Safety Constraints (C)**:
   - Latency: E[Lat] ≤ application-dependent max (50-300 ms)
   - Connection: P(Drop) ≤ 1%
   - Signal: RSRP ≥ RAT-specific minimum (-100 to -130 dBm)
   - Throughput: E[Tput] ≥ application requirement
   - CVaR bounds with 95% confidence for stochastic safety

## Mathematical Framework

See [MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md) for complete formal definitions of:

- **Section 2**: Complete SC-CMAB problem formulation
- **Section 3**: Five safety constraints with mathematical definitions
- **Section 4**: The SC-CMAB algorithm with formal pseudocode
- **Section 5**: Regret and safety violation bounds
- **Section 7**: RAT-specific characteristics and parameters

## Project Structure

```
src/
├── core/                        # Mathematical core
│   ├── context_vector.py       # x_t: Context vector construction
│   ├── arms.py                 # A: 7 Available RATs definition
│   ├── constraints.py          # C: Safety constraints + CVaR
│   ├── reward.py               # r(a, x_t): Multi-objective reward
│   └── sc_cmab.py              # Main algorithm
├── network/                     # Network layer
│   └── scanner.py              # Network detection for 7 RATs
├── ml/                          # Learning layer
│   ├── contextual_model.py      # Context-dependent reward prediction
│   ├── cvar_estimator.py        # CVaR estimation
│   └── safe_learner.py          # Safe exploration
└── agent/                       # Agent orchestration
    └── network_agent.py         # SC-CMAB orchestrator

docs/
├── MATHEMATICAL_FORMULATION.md  # Complete mathematical definitions
└── ARCHITECTURE.md              # System architecture

tests/
├── test_mathematical_formulation.py
├── test_arms.py
├── test_constraints.py
└── test_rewards.py
```

## Running the Project

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Verify Mathematical Model
```bash
python -m pytest tests/test_mathematical_formulation.py -v
```

### Step 3: Test RAT Arms
```bash
python -m pytest tests/test_arms.py -v
```

### Step 4: Test Safety Constraints
```bash
python -m pytest tests/test_constraints.py -v
```

### Step 5: Test Reward Function
```bash
python -m pytest tests/test_rewards.py -v
```

## Key Files to Review

1. **[MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md)** - Complete math with 7 RAT specifications
2. **[src/core/arms.py](src/core/arms.py)** - 7 RAT implementations (TETRA TMO/DMO, LTE, 5G, NR-SideLink, Satellite, MANET)
3. **[src/core/context_vector.py](src/core/context_vector.py)** - Context vector x_t
4. **[src/core/constraints.py](src/core/constraints.py)** - Safety constraints + CVaR
5. **[src/core/reward.py](src/core/reward.py)** - Reward function r(a, x_t)

## RAT Selection Decision Tree

The SC-CMAB algorithm follows this decision logic:

```
Observe context x_t (speed, signal, interference, congestion, ...)
    ↓
Identify accessible RATs A_t
    ↓
Filter for LATENCY safety: g_1^a(x_t) ≤ 0
    ↓
Filter for CONNECTION safety: g_2^a(x_t) ≤ 0
    ↓
Filter for SIGNAL safety: g_3^a(x_t) ≤ 0
    ↓
Filter for THROUGHPUT safety: g_4^a(x_t) ≤ 0
    ↓
Check CVaR constraints for remaining RATs
    ↓
A_t^safe = {safe RATs}
    ↓
IF A_t^safe = ∅: ABORT (no safe action) - use fallback
ELSE: Select a* = argmax reward among safe RATs
    ↓
Switch to RAT a* (if different from current)
    ↓
Observe reward r_t and update models
```

## Safety Verification Approach

The system uses two types of mathematical guarantees:

### 1. Hard Constraints (Deterministic)
Direct inequality checks that must always hold:
```python
Latency constraint: E[Lat_a] ≤ app_specific_max (20-300ms)
Connection constraint: P(Drop_a) ≤ 1% (99% availability)
Signal constraint: RSRP_a ≥ RAT_specific_min (-100 to -130 dBm)
Throughput constraint: E[Tput_a] ≥ application_requirement
```

### 2. CVaR Constraints (Probabilistic)
Statistical guarantees with confidence bounds:
```python
CVaR_0.95[Latency_a] ≤ latency_safety_bound
CVaR_0.99[Drops_a] ≤ 2%  # 99% confidence drop rate stays low
```

## Regret Analysis

The SC-CMAB algorithm achieves:
- **Expected Regret**: O(d log T √T / λ) where d is context dimension
- **Safety Violations**: O(d log T / α) with proper CVaR estimates
- Convergence to optimal safe policy as T → ∞

## First Responder Use Cases

### Scenario 1: Tactical Team on Site (High Mobility)
- **Context**: High user speed, no infrastructure
- **Available**: TETRA DMO, NR-SideLink, MANET
- **Preferred**: TETRA DMO (fast, low latency, peer-to-peer)

### Scenario 2: Wide Area Coverage (Stationary)
- **Context**: Stationary user, suburban area
- **Available**: TETRA TMO, LTE, 5G (if available)
- **Preferred**: LTE or TETRA TMO (wide coverage, reliable)

### Scenario 3: Real-Time Video Feed (Critical Latency)
- **Context**: Need <50ms latency for real-time response
- **Available**: 5G, NR-SideLink
- **Preferred**: 5G NR (5-10ms latency when available)

### Scenario 4: Emergency Backup (Lost Infrastructure)
- **Context**: Infrastructure down, no cellular coverage
- **Available**: TETRA DMO, NR-SideLink, MANET, Satellite
- **Preferred**: MANET or TETRA DMO (self-organizing, no infrastructure)

## Features Implemented

✅ **Mathematical Formulation**
- Context vector (8 components)
- 7 RAT arms with detailed characteristics
- Hard and probabilistic constraints
- CVaR-based safety guarantees
- Multi-objective reward function
- RAT-specific safety thresholds

🔄 **In Development**
- SC-CMAB algorithm core
- Safe exploration strategy
- Contextual reward model
- CVaR estimation and updates
- Safety certificate verification
- Network scanner for 7 RATs
- Integration tests

## References

- Auer et al. (2002) - Finite-time analysis of the multiarmed bandit problem
- Beygelzimer et al. (2011) - Contextual bandits with stochastic experts
- Garcia & Fernández (2015) - A comprehensive survey on safe reinforcement learning
- Rockafellar & Uryasev (2000) - Optimization of conditional value-at-risk
- Zhao et al. (2019) - Network selection in heterogeneous wireless environments
- ETSI EN 300 392 - TETRA Standards
- 3GPP TS 36.xxx - LTE Specifications
- 3GPP TS 38.xxx - 5G NR Specifications
- 3GPP TS 38.174 - 5G V2X (Sidelink)

## Contributing

This is a thesis project on Safety-Constrained CMAB for first responder RAT selection. Issues and pull requests welcome.

## License

MIT License
