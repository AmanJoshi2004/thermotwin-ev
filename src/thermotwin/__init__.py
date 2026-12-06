"""ThermoTwin: a virtual temperature sensor and thermal headroom forecaster for PMSMs."""

import sys

# macOS: LightGBM and PyTorch each ship an OpenMP runtime, and they do not mix.
# - Loading PyTorch's first makes LightGBM crash (segmentation fault) when it trains.
# - Once LightGBM's thread pool has run, a multi-threaded PyTorch op deadlocks.
# So import LightGBM first and keep PyTorch single-threaded (our networks are small).
try:  # pragma: no cover - depends on the platform
    import lightgbm  # noqa: F401
except ImportError:  # pragma: no cover
    pass
if sys.platform == "darwin":  # pragma: no cover
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass

__version__ = "0.2.0"
