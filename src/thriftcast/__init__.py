"""Thriftcast: a small time-series foundation model trained from scratch."""

from typing import Any

__version__ = "0.0.1"
__all__ = ["Forecast", "Model", "forecast", "load"]


def __getattr__(name: str) -> Any:
    # Lazy, so the data and evaluation tools do not import torch through the package.
    if name in __all__:
        from thriftcast import api

        return getattr(api, name)
    raise AttributeError(name)
