"""Tests for network selection agent."""

import pytest
from src.agent import NetworkSelectionAgent


class TestNetworkSelectionAgent:
    """Test cases for NetworkSelectionAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent instance."""
        return NetworkSelectionAgent()

    def test_agent_initialization(self, agent):
        """Test agent initialization."""
        assert agent is not None
        assert agent.available_networks == []
        assert agent.current_network is None

    def test_scan_networks(self, agent):
        """Test network scanning."""
        networks = agent.scan_networks()
        assert isinstance(networks, list)

    def test_select_best_network_no_networks(self, agent):
        """Test network selection with no available networks."""
        result = agent.select_best_network(networks=[])
        assert result is None
