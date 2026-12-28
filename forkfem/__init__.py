"""ForkFEM. Importing this package does not open a device or start a worker."""

__version__ = "0.1.0"

from .model import Model
from .lab import Lab

__all__ = ["Lab", "Model", "__version__"]
