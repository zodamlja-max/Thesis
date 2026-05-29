# AI Wireless Network Selection Agent

## Overview
An intelligent agent that monitors available wireless networks and automatically selects the optimal network based on:
- **Context**: Location, time, network type
- **Network Availability**: Signal strength, connectivity status
- **User Speed Requirements**: Application bandwidth needs, latency sensitivity

## Project Goals
1. Develop autonomous network selection algorithms
2. Implement ML/AI models for network quality prediction
3. Create adaptive switching mechanisms
4. Minimize latency and connection drops
5. Optimize battery and bandwidth usage

## Architecture

### Core Modules
- **Network Scanner**: Enumerate available wireless networks (WiFi, LTE, 5G, etc.)
- **Network Profiler**: Assess network characteristics (speed, latency, stability, cost)
- **Context Manager**: Track user location, application requirements, historical data
- **Decision Engine**: AI model to select optimal network
- **Connection Handler**: Manage network switching and transitions
- **Analytics**: Log decisions and performance metrics

## Technology Stack
- **Language**: Python 3.9+
- **ML Framework**: TensorFlow/PyTorch or Scikit-learn
- **Networking**: Scapy, psutil, platform-specific APIs
- **Data**: Pandas, NumPy
- **Testing**: pytest

## Folder Structure
```
Thesis/
├── src/
│   ├── agent/              # Main agent logic
│   ├── network/            # Network detection & management
│   ├── ml/                 # ML models and training
│   ├── context/            # Context management
│   └── utils/              # Utilities
├── data/                   # Datasets for training
├── notebooks/              # Jupyter notebooks for experiments
├── tests/                  # Unit and integration tests
├── docs/                   # Documentation
├── requirements.txt        # Dependencies
├── setup.py                # Package setup
└── README.md               # This file
```

## Quick Start

### Installation
```bash
git clone https://github.com/zodamlja-max/Thesis.git
cd Thesis
pip install -r requirements.txt
```

### Usage
```python
from src.agent import NetworkSelectionAgent

agent = NetworkSelectionAgent()
agent.start_monitoring()
agent.select_best_network()
```

## Features (Planned)
- [ ] Real-time network scanning
- [ ] Signal strength monitoring
- [ ] Speed/latency testing
- [ ] ML-based network ranking
- [ ] Automatic network switching
- [ ] User preference learning
- [ ] Cost consideration (metered networks)
- [ ] Fallback mechanism
- [ ] Performance analytics dashboard

## Documentation
See `/docs` for detailed documentation on:
- Network detection algorithms
- ML model architecture
- Integration examples
- API reference

## Contributing
This is a thesis project. For contributions, please create an issue first.

## License
MIT License
