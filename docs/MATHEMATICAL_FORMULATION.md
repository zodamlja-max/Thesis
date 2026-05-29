# Mathematical Formulation: Safety-Constrained CMAB for RAT Selection

## 1. Problem Statement

For mission-critical first responders, Radio Access Technology (RAT) selection must be formulated as a safety-constrained contextual multi-armed bandit problem that balances exploration of network conditions with guaranteed safety constraints.

## 2. Formal Model

### 2.1 The RAT Selection Problem as SC-CMAB

**Decision Instance**: At each time step $t \in \{1, 2, ..., T\}$, the agent observes:

$$\mathcal{I}_t = (\mathbf{x}_t, \mathcal{A}_t, \mathbf{C})$$

Where:
- $\mathbf{x}_t \in \mathbb{R}^d$ is the **context vector** at time $t$
- $\mathcal{A}_t \subseteq \mathcal{A}$ is the **set of available arms** (RATs) at time $t$
- $\mathbf{C}$ is the set of **safety constraints**

### 2.2 Context Vector: $\mathbf{x}_t$

The context vector encodes the environment and captures the state that influences optimal RAT selection:

$$\mathbf{x}_t = [x_{1,t}, x_{2,t}, ..., x_{d,t}]^T \in \mathbb{R}^d$$

**Normalized Components**:

| Component | Symbol | Domain | Physical Meaning |
|-----------|--------|--------|------------------|
| User Speed | $x_{\text{speed}}$ | $[0, 1]$ | Normalized velocity (0 = stationary, 1 = max mobility) |
| RSRP (Ref. Signal Rx Power) | $x_{\text{rsrp}}$ | $[-1, 1]$ | Signal quality per RAT (normalized) |
| Interference Level | $x_{\text{int}}$ | $[0, 1]$ | Normalized interference power |
| Congestion | $x_{\text{cong}}$ | $[0, 1]$ | Network load/number of active users |
| User Location | $x_{\text{loc}}$ | $\mathbb{R}^2$ | Geographic coordinates (lat, lon) |
| Time of Day | $x_{\text{time}}$ | $[0, 1]$ | Normalized circadian pattern |
| Battery Level | $x_{\text{batt}}$ | $[0, 1]$ | Remaining battery percentage |
| Latency History | $x_{\text{lat,hist}}$ | $\mathbb{R}$ | Recent latency variance |

**Mathematical Definition**:
$$\mathbf{x}_t = [\hat{v}_t, \tilde{\text{rsrp}}_t, \tilde{\text{int}}_t, \hat{\rho}_t, \mathbf{\ell}_t, \tau_t, \beta_t, \sigma_{\text{lat},t}]^T$$

Where all components are normalized to $[0,1]$ via min-max scaling:
$$\tilde{z} = \frac{z - z_{\min}}{z_{\max} - z_{\min}}$$

### 2.3 Arms: Available RATs $\mathcal{A}$

Define the set of available Radio Access Technologies:

$$\mathcal{A} = \{\text{TETRA-TMO}, \text{TETRA-DMO}, \text{LTE}, \text{5G}, \text{NR-SideLink}, \text{Satellite}, \text{MANET}\}$$

At time $t$, the **available arms** are:
$$\mathcal{A}_t = \{a \in \mathcal{A} : a \text{ is physically accessible at time } t\}$$

Each arm $a$ has **intrinsic characteristics**:

$$\Theta_a = \{\mu_a, \sigma_a, f_{\min}^a, f_{\max}^a, B_a, E_a, m_a, d_a\}$$

Where:
- $\mu_a$: Mean expected reward (throughput)
- $\sigma_a$: Reward variance
- $f_{\min}^a, f_{\max}^a$: Frequency band range
- $B_a$: Bandwidth
- $E_a$: Energy consumption profile
- $m_a$: Network mode (TMO=infrastructure-dependent, DMO=peer-to-peer, etc.)
- $d_a$: Maximum transmission distance (range)

#### RAT Characteristics Table

| RAT | Coverage | Bandwidth | Range | Infrastructure | Latency | Power | Cost |
|-----|----------|-----------|-------|-----------------|---------|-------|------|
| TETRA-TMO | Regional | 25 kHz | ~30 km | Required | 50-100 ms | Low | High |
| TETRA-DMO | Local | 25 kHz | ~3 km | Independent | 20-50 ms | Low | N/A |
| LTE | Wide | 20 MHz | ~35 km | Required | 30-100 ms | High | Medium |
| 5G | Local/Wide | 100 MHz | ~2-10 km | Required | 1-10 ms | Very High | High |
| NR-SideLink | Ad-hoc | 20-100 MHz | ~1-2 km | Independent | 5-50 ms | Medium | N/A |
| Satellite | Global | 5-50 MHz | Global | Always | 500-700 ms | Medium | Very High |
| MANET | Ad-hoc | Variable | ~1 km | Independent | 50-200 ms | Low-Med | N/A |

### 2.4 Reward Function: $r(a, \mathbf{x}_t)$

The reward is a **context-dependent, multi-objective function**:

$$r(a, \mathbf{x}_t) = w_{\text{tput}}(\mathbf{x}_t) \cdot r_{\text{tput}}(a, \mathbf{x}_t) + w_{\text{lat}}(\mathbf{x}_t) \cdot r_{\text{lat}}(a, \mathbf{x}_t) + w_{\text{rel}}(\mathbf{x}_t) \cdot r_{\text{rel}}(a, \mathbf{x}_t)$$

**Component 1 - Throughput Reward**:
$$r_{\text{tput}}(a, \mathbf{x}_t) = \frac{\text{Tput}_a(t)}{\text{Tput}_{\text{max}}} \in [0, 1]$$

Where $\text{Tput}_a(t)$ is measured throughput on RAT $a$ at time $t$.

**Component 2 - Latency Reward**:
$$r_{\text{lat}}(a, \mathbf{x}_t) = \begin{cases}
1 & \text{if } \text{Lat}_a(t) < \text{Lat}_{\text{threshold}} \\
\frac{\text{Lat}_{\text{max}} - \text{Lat}_a(t)}{\text{Lat}_{\text{max}} - \text{Lat}_{\text{threshold}}} & \text{if } \text{Lat}_{\text{threshold}} \leq \text{Lat}_a(t) \leq \text{Lat}_{\text{max}} \\
0 & \text{if } \text{Lat}_a(t) > \text{Lat}_{\text{max}}
\end{cases}$$

**Component 3 - Reliability Reward**:
$$r_{\text{rel}}(a, \mathbf{x}_t) = (1 - P_{\text{drop}}^a) \cdot (1 - \hat{\sigma}_{\text{rsrp}}^a)$$

Where:
- $P_{\text{drop}}^a$: Estimated packet drop probability on RAT $a$
- $\hat{\sigma}_{\text{rsrp}}^a$: Normalized signal quality variance

**Weight Selection**: Depends on context:
$$\mathbf{w}(\mathbf{x}_t) = [w_{\text{tput}}(\mathbf{x}_t), w_{\text{lat}}(\mathbf{x}_t), w_{\text{rel}}(\mathbf{x}_t)]^T$$

For mission-critical: $w_{\text{rel}}(\mathbf{x}_t)$ is maximized.

## 3. Safety Constraints Framework

### 3.1 Hard Safety Constraints

At time $t$, action $a$ is **admissible** only if:

$$a \in \mathcal{A}_t^{\text{safe}} = \{a \in \mathcal{A}_t : \mathbf{g}_a(\mathbf{x}_t) \leq \mathbf{0}\}$$

Where $\mathbf{g}_a: \mathbb{R}^d \to \mathbb{R}^m$ is the vector of **m constraint functions**:

$$\mathbf{g}_a(\mathbf{x}_t) = \begin{bmatrix}
 g_1^a(\mathbf{x}_t) \\
 g_2^a(\mathbf{x}_t) \\
 \vdots \\
 g_m^a(\mathbf{x}_t)
\end{bmatrix}$$

### 3.2 Specific Safety Constraints

#### Constraint 1: Latency Safety

$$g_1^a(\mathbf{x}_t) = \mathbb{E}[\text{Lat}_a(t) | \mathbf{x}_t] - \text{Lat}_{\text{max}}$$

Must ensure: $\mathbb{E}[\text{Lat}_a(t) | \mathbf{x}_t] \leq \text{Lat}_{\text{max}}$

For mission-critical first responders:
- **Real-time speech**: $\text{Lat}_{\text{max}} = 50$ ms (TETRA-DMO, NR-SideLink preferred)
- **Real-time video**: $\text{Lat}_{\text{max}} = 150$ ms (LTE, 5G)
- **Data transfer**: $\text{Lat}_{\text{max}} = 300$ ms (Satellite acceptable)
- **Emergency alert**: $\text{Lat}_{\text{max}} = 100$ ms (any infrastructure RAT)

#### Constraint 2: Connection Continuity Safety

$$g_2^a(\mathbf{x}_t) = P(\text{Disconnection}_a | \mathbf{x}_t) - P_{\text{drop,max}}$$

Must ensure: $P(\text{Disconnection}_a | \mathbf{x}_t) \leq P_{\text{drop,max}}$

For first responders: $P_{\text{drop,max}} = 0.01$ (99% availability)

#### Constraint 3: Signal Quality Safety

$$g_3^a(\mathbf{x}_t) = -\text{RSRP}_a(t) + \text{RSRP}_{\text{min}}$$

Must ensure: $\text{RSRP}_a(t) \geq \text{RSRP}_{\text{min}}$

RAT-specific thresholds:
- TETRA: RSRP ≥ -100 dBm (robust receivers)
- LTE/5G: RSRP ≥ -130 dBm
- NR-SideLink: RSRP ≥ -110 dBm
- Satellite: Variable (acquisition dependent)

#### Constraint 4: Throughput Adequacy

$$g_4^a(\mathbf{x}_t) = \text{Tput}_{\text{min}} - \mathbb{E}[\text{Tput}_a(t) | \mathbf{x}_t]$$

Must ensure: $\mathbb{E}[\text{Tput}_a(t) | \mathbf{x}_t] \geq \text{Tput}_{\text{min}}$

Application-dependent:
- Voice: 4-16 kbps (all RATs sufficient)
- Video: 500 kbps - 2 Mbps (LTE, 5G, NR-SideLink)
- File transfer: 1 Mbps+ (LTE, 5G preferred)

#### Constraint 5: Coverage and Accessibility

$$g_5^a(\mathbf{x}_t) = \begin{cases}
0 & \text{if } a \text{ is in coverage at location } \mathbf{x}_{\text{loc}} \\
1 & \text{otherwise}
\end{cases}$$

Must ensure: RAT is physically accessible at current location.

### 3.3 Probabilistic Safety Guarantees: CVaR Formulation

For **stochastic constraints**, we use **Conditional Value at Risk (CVaR)** at confidence level $1-\alpha$:

$$\text{CVaR}_{1-\alpha}[g_i^a(\mathbf{x}_t)] \leq 0$$

Formal definition of CVaR:

$$\text{CVaR}_{1-\alpha}[Z] = \mathbb{E}[Z | Z \geq \text{VaR}_{1-\alpha}[Z]]$$

Where:
- $Z = g_i^a(\mathbf{x}_t)$ is the constraint violation random variable
- $\text{VaR}_{1-\alpha}[Z]$ is the $(1-\alpha)$-quantile of $Z$

**For Latency CVaR Constraint**:

$$\text{CVaR}_{1-\alpha}[\text{Lat}_a(t) | \mathbf{x}_t] \leq \text{Lat}_{\text{safety}}$$

Example: CVaR with $\alpha = 0.05$ means we guarantee that with 95% confidence, latency worst-case violations won't exceed $\text{Lat}_{\text{safety}}$.

**For Connection Drop CVaR Constraint**:

$$\text{CVaR}_{1-\alpha}[\mathbb{1}_{\text{Disconnection}}] \leq P_{\text{drop,safety}}$$

### 3.4 Mathematical Certificates for Safety Verification

**Lyapunov Certificate for Latency**:

Construct a Lyapunov function to certify that if the agent selects $a$, latency bounds are maintained:

$$V_a(\mathbf{x}_t) = \mathbb{E}[\text{Lat}_a(t+\Delta t) | \mathbf{x}_t] - \mathbb{E}[\text{Lat}_a(t) | \mathbf{x}_t]$$

Safety is certified if: $V_a(\mathbf{x}_t) \leq -\beta \cdot \mathbb{1}_{\{\text{Lat}_a(t) > \text{Lat}_{\text{threshold}}\}}$ for some $\beta > 0$

**Reachability Certificate for Connection**:

For connection drops, maintain a reachability set $\mathcal{R}_a(t)$ that guarantees recovery:

$$\mathcal{R}_a(t) = \{\mathbf{x} : P(\text{reconnection in } \tau \text{ sec} | \mathbf{x}) \geq 1 - \epsilon\}$$

Allow selecting $a$ only if current state is in safe set:
$$\mathbf{x}_t \in \mathcal{R}_a(t) \implies a \text{ is admissible}$$

## 4. The SC-CMAB Algorithm

### 4.1 Formal Algorithm Definition

**For each time step $t = 1, 2, ..., T$:**

1. **Observe context**: $\mathbf{x}_t$

2. **Identify available arms**: $\mathcal{A}_t$

3. **Compute safe set**:
   $$\mathcal{A}_t^{\text{safe}} = \{a \in \mathcal{A}_t : \mathbf{g}_a(\mathbf{x}_t) \leq \mathbf{0}, \, \text{CVaR}_{1-\alpha}[\mathbf{g}_a] \leq 0\}$$

4. **Safety Check**: 
   - If $\mathcal{A}_t^{\text{safe}} = \emptyset$: **ABORT** - no safe action exists
   - Else: Proceed

5. **Select action** using exploration-exploitation strategy:
   $$a_t^* = \arg\max_{a \in \mathcal{A}_t^{\text{safe}}} \left[\hat{\mu}_a(\mathbf{x}_t) - \lambda_t \sqrt{\frac{\log t}{N_a(t)}}\right]$$

   Where:
   - $\hat{\mu}_a(\mathbf{x}_t)$ is the estimated context-dependent reward for arm $a$
   - $N_a(t)$ is the number of times arm $a$ has been selected with context $\mathbf{x}_t$
   - $\lambda_t$ is the exploration coefficient (UCB-style)

6. **Execute action**: Switch to RAT $a_t^*$ (if not currently on it)

7. **Observe reward**: $r_t = r(a_t^*, \mathbf{x}_t)$

8. **Observe constraint outcomes**: Verify $\mathbf{g}_{a_t^*}(\mathbf{x}_t)$ in practice

9. **Update models**:
   - Update $\hat{\mu}_a(\mathbf{x}_t)$ using temporal difference learning or regression
   - Update CVaR estimates
   - Update constraint models

### 4.2 Exploration-Exploitation Trade-off with Safety

Use **Safe Exploration Strategy**:

$$\text{Exploration Rate} = \eta(t) = \frac{\eta_0}{\sqrt{t}}$$

When exploring:
- Only select among arms with **highest safety margin**: $\max_a \text{Margin}_a = -\max_a g_i^a(\mathbf{x}_t)$
- Increase exploration in well-known safe regions
- Reduce exploration in regions with tight safety constraints

## 5. Regret Analysis

### 5.1 Expected Regret Bound

The **cumulative regret** is:

$$R(T) = \sum_{t=1}^T [r^*(\mathbf{x}_t) - r(a_t^*, \mathbf{x}_t)]$$

Where $r^*(\mathbf{x}_t) = \max_{a \in \mathcal{A}_t^{\text{safe}}} r(a, \mathbf{x}_t)$ is the best possible reward.

**Regret Bound** (under standard assumptions):

$$\mathbb{E}[R(T)] = O(d \log T \sqrt{T} / \lambda)$$

Where $d$ is context dimension, $\lambda$ is the policy class complexity.

### 5.2 Safety Violation Bound

Number of constraint violations (averaged):

$$\text{Violations} = O\left(\frac{d \log T}{\alpha}\right)$$

With proper CVaR estimates, safety violations decrease as $O(1/\sqrt{T})$.

## 6. Parameter Summary

| Parameter | Symbol | Typical Value | Meaning |
|-----------|--------|---------------|----------|
| Max Latency | $\text{Lat}_{\max}$ | 50-300 ms | Hard upper bound for mission-critical |
| Safety Latency | $\text{Lat}_{\text{safety}}$ | 100-400 ms | CVaR threshold for stochastic guarantee |
| Max Drop Probability | $P_{\text{drop,max}}$ | 0.01 | 99% uptime requirement |
| CVaR Confidence | $\alpha$ | 0.05 | 95% confidence level |
| Exploration Rate | $\eta_0$ | 0.1-0.5 | Initial exploration coefficient |
| Context Dimension | $d$ | 8-12 | Number of context features |
| Number of RATs | $|\mathcal{A}|$ | 7 | TETRA-TMO, TETRA-DMO, LTE, 5G, NR-SideLink, Satellite, MANET |

## 7. RAT-Specific Characteristics for SC-CMAB

### TETRA TMO (Terrestrial Mobile Operating)
- **Infrastructure**: Network-based, requires base station
- **Coverage**: Regional (~30 km range)
- **Latency**: 50-100 ms (typically 50-80 ms)
- **Reliability**: 99%+ (mission-critical systems)
- **Bandwidth**: 25 kHz channels
- **Power**: Low consumption (~1-2W)
- **Cost**: High subscription/licensing
- **Context dependency**: Excellent in urban areas with infrastructure

### TETRA DMO (Direct Mode Operation)
- **Infrastructure**: Peer-to-peer, infrastructure-independent
- **Coverage**: Local (~3 km range)
- **Latency**: 20-50 ms (fast)
- **Reliability**: 95-98% (limited by range)
- **Bandwidth**: 25 kHz channels
- **Power**: Low consumption (~1-2W)
- **Cost**: No recurring fees (hardware cost)
- **Context dependency**: Superior for tactical teams, small range

### LTE (4G)
- **Infrastructure**: Network-based, widespread coverage
- **Coverage**: Wide (~35 km range)
- **Latency**: 30-100 ms
- **Reliability**: 98-99.5%
- **Bandwidth**: 20 MHz channels
- **Power**: High consumption (~3-5W)
- **Cost**: Medium subscription fees
- **Context dependency**: Best for broadband data, commercial networks

### 5G NR (New Radio)
- **Infrastructure**: Network-based, growing coverage
- **Coverage**: Local to wide (~2-10 km range)
- **Latency**: 1-10 ms (ultra-low)
- **Reliability**: 99%+ (when available)
- **Bandwidth**: 100 MHz+ channels
- **Power**: Very high consumption (~4-8W)
- **Cost**: High subscription fees
- **Context dependency**: Best for real-time video, low latency critical

### NR-Sidelink (V2X Communication)
- **Infrastructure**: Peer-to-peer (device-to-device), infrastructure-optional
- **Coverage**: Ad-hoc (~1-2 km range)
- **Latency**: 5-50 ms (depending on relay hops)
- **Reliability**: 95-99% (depending on network density)
- **Bandwidth**: 20-100 MHz (shared spectrum)
- **Power**: Medium consumption (~2-4W)
- **Cost**: No additional fees (part of device)
- **Context dependency**: Excellent for team coordination, ad-hoc networks

### Satellite
- **Infrastructure**: Always available globally
- **Coverage**: Global (everywhere)
- **Latency**: 500-700 ms (due to orbital mechanics)
- **Reliability**: 99%+ (unaffected by terrestrial conditions)
- **Bandwidth**: 5-50 MHz (limited)
- **Power**: Medium consumption (~2-3W)
- **Cost**: Very high per-GB charges ($10-100/GB)
- **Context dependency**: Last resort, unacceptable latency except for messaging

### MANET (Mobile Ad-hoc Network)
- **Infrastructure**: Peer-to-peer, self-organizing mesh
- **Coverage**: Ad-hoc (~1 km per hop)
- **Latency**: 50-200 ms (depends on path length)
- **Reliability**: 85-95% (varies with network topology)
- **Bandwidth**: Variable (limited by wireless medium)
- **Power**: Low-medium consumption (~1-3W)
- **Cost**: No recurring fees (mesh protocol)
- **Context dependency**: Valuable when infrastructure unavailable

## 8. References and Related Work

- **CMAB Theory**: Auer et al. (2002), Beygelzimer et al. (2011)
- **Safe RL**: Garcia & Fernández (2015), Altman (1998)
- **CVaR Optimization**: Rockafellar & Uryasev (2000, 2002)
- **Network Selection**: Vesely & Schlegel (2017), Zhao et al. (2019)
- **TETRA Specifications**: ETSI EN 300 392 series
- **3GPP Standards**: LTE/5G specifications (3GPP TS 36.xxx, 38.xxx)
- **5G Sidelink**: 3GPP TS 38.174 (V2X and ProSe)
