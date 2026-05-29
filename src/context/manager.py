"""Context manager for tracking user state and application requirements."""

import logging
from typing import Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class UserContext:
    """User context information."""
    location: Optional[str] = None
    time: datetime = field(default_factory=datetime.now)
    speed_requirement: float = 0.0  # Mbps
    latency_requirement: float = 100.0  # ms
    cost_sensitive: bool = False
    power_saving_mode: bool = False
    user_preferences: Dict = field(default_factory=dict)


class ContextManager:
    """Manages user context and application requirements."""

    def __init__(self):
        """Initialize context manager."""
        self.current_context = UserContext()
        self.context_history = []
        logger.info("Context Manager initialized")

    def update_location(self, location: str):
        """Update user location.
        
        Args:
            location: User location (e.g., coordinates, place name)
        """
        self.current_context.location = location
        logger.debug(f"Location updated: {location}")

    def set_speed_requirement(self, speed_mbps: float):
        """Set minimum required network speed.
        
        Args:
            speed_mbps: Minimum speed in Mbps
        """
        self.current_context.speed_requirement = speed_mbps

    def set_latency_requirement(self, latency_ms: float):
        """Set maximum acceptable latency.
        
        Args:
            latency_ms: Maximum latency in milliseconds
        """
        self.current_context.latency_requirement = latency_ms

    def get_context(self) -> UserContext:
        """Get current context.
        
        Returns:
            Current user context
        """
        return self.current_context
