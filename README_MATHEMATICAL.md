# AI Wireless Network Selection for First Responders: Safety-Constrained CMAB

## Project Overview

This thesis project develops a mathematically rigorous AI system for mission-critical Radio Access Technology (RAT) selection. The system is formulated as a **Safety-Constrained Contextual Multi-Armed Bandit (SC-CMAB)** problem, specifically designed for first responders who require:

- **Guaranteed latency bounds** (50-200 ms for real-time communication)
- **High availability** (99%+ connection continuity)
- **Reliable decision-making** even under incomplete information
- **Formal safety verification** via mathematical certificates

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
   - LMR (Land Mobile Radio) - always available, low bandwidth
   - LTE/4G - medium range, medium performance
   - 5G - high performance, limited coverage
   - Satellite - global coverage, high latency
   - WiFi - local coverage, variable quality
   - Emergency network - backup, always available

3. **Safety Constraints (C)**:
   - Latency: E[Lat] ≤ 100 ms
   - Connection: P(Drop) ≤ 1%
   - Signal: RSRP ≥ -130 dBm
   - Throughput: E[Tput] ≥ 1 Mbps
   - CVaR bounds with 95% confidence

## Mathematical Framework

See [MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md) for complete formal definitions of:

- **Section 2**: Complete SC-CMAB problem formulation
- **Section 3**: Five safety constraints with mathematical definitions
- **Section 4**: The SC-CMAB algorithm with formal pseudocode
- **Section 5**: Regret and safety violation bounds

## Project Structure

```
src/
├── core/                    # Mathematical core
│   ├── context_vector.py   # x_t: Context vector construction
│   ├── arms.py             # A: Available RATs definition
│   ├── constraints.py      # C: Safety constraints + CVaR
│   ├── reward.py           # r(a, x_t): Multi-objective reward
│   └── sc_cmab.py          # Main algorithm
├── network/                 # Network layer
│   └── scanner.py          # Network detection
├── ml/                      # Learning layer
│   ├── contextual_model.py  # Context-dependent reward prediction
│   ├── cvar_estimator.py    # CVaR estimation
│   └── safe_learner.py      # Safe exploration
└── agent/                   # Agent orchestration
    └── network_agent.py     # SC-CMAB orchestrator
```

## Running the Project

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Verify Mathematical Model
```bash
python -m pytest tests/test_mathematical_formulation.py
```

### Step 3: Test SC-CMAB Algorithm
```bash
python examples/simulate_sc_cmab.py
```

### Step 4: Analyze Safety Guarantees
```bash
python examples/analyze_safety_certificates.py
```

## Key Files to Review

1. **[MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md)** - Complete mathematical definitions
2. **[src/core/context_vector.py](src/core/context_vector.py)** - Context vector x_t implementation
3. **[src/core/arms.py](src/core/arms.py)** - RAT arms definition
4. **[src/core/constraints.py](src/core/constraints.py)** - Safety constraints + CVaR
5. **[src/core/reward.py](src/core/reward.py)** - Reward function r(a, x_t)

## Features Implemented

✅ **Mathematical Formulation**
- Context vector (8 components)
- RAT arms with characteristics
- Hard and probabilistic constraints
- CVaR-based safety guarantees
- Multi-objective reward function

🔄 **In Development**
- SC-CMAB algorithm core
- Safe exploration strategy
- Contextual reward model
- CVaR estimation and updates
- Safety certificate verification
- Network integration

## Safety Verification Approach

The system uses two types of mathematical guarantees:

### 1. Hard Constraints (Deterministic)
Direct inequality checks that must always hold:
```python
Latency constraint: E[Lat_a] ≤ 100 ms (with 20% safety margin)
Connection constraint: P(Drop_a) ≤ 1% (with 50% safety margin)
Signal constraint: RSRP_a ≥ -130 dBm (with 15 dBm margin)
```

### 2. CVaR Constraints (Probabilistic)
Statistical guarantees with confidence bounds:
```python
CVaR_0.95[Latency_a] ≤ 150 ms  # 95% confidence worst-case is ≤ 150ms
CVaR_0.99[Drops_a] ≤ 2%        # 99% confidence drop rate stays low
```

## Regret Analysis

The SC-CMAB algorithm achieves:
- **Expected Regret**: O(d log T √T / λ) where d is context dimension
- **Safety Violations**: O(d log T / α) with proper CVaR estimates
- Convergence to optimal safe policy as T → ∞

## References

- Auer et al. (2002) - Finite-time analysis of the multiarmed bandit problem
- Beygelzimer et al. (2011) - Contextual bandits with stochastic experts
- Garcia & Fernández (2015) - A comprehensive survey on safe reinforcement learning
- Rockafellar & Uryasev (2000) - Optimization of conditional value-at-risk
- Zhao et al. (2019) - Network selection in heterogeneous wireless environments

## Contributing

This is a thesis project. Issues and pull requests welcome.

## License

MIT License
