"""Trading strategy: early warning, meta strategy, deflated Sharpe."""

from geom_herd.strategy.deflated_sharpe import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    summarise_dsr,
)
from geom_herd.strategy.early_warning import (
    EarlyWarningConfig,
    EarlyWarningSystem,
    backtest_early_warning,
)
from geom_herd.strategy.meta_strategy import (
    CurvatureMetaStrategy,
    StrategyConfig,
    run_backtest,
)

__all__ = [
    "CurvatureMetaStrategy",
    "EarlyWarningConfig",
    "EarlyWarningSystem",
    "StrategyConfig",
    "backtest_early_warning",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "probabilistic_sharpe_ratio",
    "run_backtest",
    "sharpe_ratio",
    "summarise_dsr",
]
