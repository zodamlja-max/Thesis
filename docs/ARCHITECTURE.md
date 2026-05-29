# System Architecture

## Overview

The AI Wireless Network Selection Agent uses a modular architecture with the following components:

```
┌─────────────────────────────────────────────────────┐
│         User Application / Interface                │
└──────────────────┬──────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────┐
│      NetworkSelectionAgent (Main Orchestrator)      │
├──────────────────────────────────────────────────────┤
│ • Decision making                                   │
│ • Network switching logic                          │
│ • Performance tracking                             │
└──────────────────┬──────────────────────────────────┘
                   │
        ┌──────────┼──────────┬──────────┐
        │          │          │          │
        ▼          ▼          ▼          ▼
   ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
   │Network │ │ ML     │ │Context │ │Analytics
   │Scanner │ │ Models │ │Manager │ │Logger  
   └────────┘ └────────┘ └────────┘ └────────┘
```

## Module Descriptions

### Network Scanner (`src/network/scanner.py`)
- Detects available wireless networks (WiFi, LTE, 5G)
- Measures signal strength
- Tests speed and latency
- Platform-specific implementations (macOS, Windows, Linux)

### ML Models (`src/ml/network_selector.py`)
- Scores networks based on features
- Learns from user behavior
- Predicts optimal network for given context
- Ensemble approach combining multiple factors

### Context Manager (`src/context/manager.py`)
- Tracks user location and time
- Maintains application requirements (speed, latency)
- Stores user preferences
- Manages cost sensitivity settings

### Main Agent (`src/agent/network_agent.py`)
- Orchestrates all components
- Makes final network selection decision
- Manages network transitions
- Logs decisions for analysis

## Decision Flow

1. **Network Scanning**: Periodically scan for available networks
2. **Feature Extraction**: Collect metrics (signal, speed, latency, cost)
3. **Context Enrichment**: Add user context (location, preferences, requirements)
4. **Scoring**: ML model scores each network
5. **Selection**: Choose network with highest score
6. **Switching**: If better network found, switch with minimal disruption
7. **Logging**: Record decision and outcome

## Data Flow

```
Available Networks → Feature Extraction → ML Scoring → Ranked Networks
                                    ↓
                            User Context
                                    ↓
                         Historical Performance
                                    ↓
                           Final Selection
```
