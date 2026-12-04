"""EasyNanoDuo: serial shared-variable gradient consensus for two objectives."""
from .dual_gradient import collect_serial_gradients

__all__ = ["collect_serial_gradients"]
