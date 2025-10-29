from .scalping import MicroScalpingStrategy
from .momentum import MomentumStrategy
from .mean_reversion import MeanReversionStrategy
from .rsi_front_run import RSIFrontRunStrategy
from .reversal_2min import Reversal2MinStrategy

STRATEGY_REGISTRY = {
    "scalping": MicroScalpingStrategy,
    "momentum": MomentumStrategy,
    "mean_reversion": MeanReversionStrategy,
    "rsi_front_run": RSIFrontRunStrategy,
    "reversal_2min": Reversal2MinStrategy,
}

__all__ = [
    "STRATEGY_REGISTRY",
    "MicroScalpingStrategy",
    "MomentumStrategy",
    "MeanReversionStrategy",
    "RSIFrontRunStrategy",
    "Reversal2MinStrategy",
]
