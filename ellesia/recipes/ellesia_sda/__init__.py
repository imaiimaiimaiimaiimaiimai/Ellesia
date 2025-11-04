"""
Ellesia - Seventh-day Adventist AI Assistant Training Module
"""

from ellesia.recipes.ellesia_sda.config import (
    get_default_config,
    get_high_quality_config,
    get_quick_test_config,
)
from ellesia.recipes.ellesia_sda.train import EllesiaConfig, ellesia_main

__all__ = [
    "EllesiaConfig",
    "ellesia_main",
    "get_default_config",
    "get_quick_test_config",
    "get_high_quality_config",
]
