"""Verify every canonical public import works.

This file's job is to fail loudly when the public API surface
breaks. Add new imports here whenever a new public name is added
to a `geom_herd.<sub>.__init__.py`.
"""

from __future__ import annotations


def test_top_level() -> None:
    import geom_herd

    assert geom_herd.__version__ == "0.1.0"


def test_abm_exports() -> None:
    from geom_herd.abm import (  # noqa: F401
        AgentType,
        ChenABMParams,
        ChenAsymmetricABM,
        ContBouchaudModel,
        ContBouchaudParams,
        HeterogeneousABM,
        LLMAgentConfig,
        LLMAugmentedABM,
        LLMTrader,
        MarketPopulation,
        NIKKEI_PARAMS,
        OnVectorABM,
        OnVectorABMParams,
        SHANGHAI_PARAMS,
        SP500_PARAMS,
        run_chen_validation,
        run_phase_transition_sweep,
    )


def test_geometry_exports() -> None:
    from geom_herd.geometry import (  # noqa: F401
        GEO_DIM,
        GEO_NAMES,
        HIST_BIN_EDGES,
        SINKHORN_REG,
        OllivierRicciCurvature,
        agent_graph_to_networkx,
        augmented_csad_regression,
        between_within_ratio,
        compute_geo_features,
        compute_geometric_metrics,
        compute_orc_for_graph,
        corr_matrix_from_window,
        csad_curvature_theoretical,
        edge_list_from_corr,
        extract_geo_features_timeseries,
        geo_vector_from_corr,
        geo_vector_from_window,
        granger_causality_test,
        neckpinch_indicator,
        print_bridge_report,
        rolling_corr_graphs,
        rolling_mean_kappa,
        v_effective,
        validate_csad_curvature_bridge,
    )


def test_tokenizer_exports() -> None:
    from geom_herd.tokenizer import (  # noqa: F401
        HierarchicalTokenizer,
        NumpyVectorQuantizer,
        SimpleEncoder,
        TokenizerConfig,
        effective_vocabulary,
        tokenize_abm_output,
        vocabulary_collapse_curve,
    )


def test_strategy_exports() -> None:
    from geom_herd.strategy import (  # noqa: F401
        CurvatureMetaStrategy,
        EarlyWarningConfig,
        EarlyWarningSystem,
        StrategyConfig,
        backtest_early_warning,
        deflated_sharpe_ratio,
        expected_max_sharpe,
        probabilistic_sharpe_ratio,
        run_backtest,
        sharpe_ratio,
        summarise_dsr,
    )


def test_utils_exports() -> None:
    from geom_herd.utils import (  # noqa: F401
        compute_all_stylized_facts,
        csad_measure,
        fat_tail_exponent,
        leverage_effect,
        plot_comprehensive_validation,
        plot_curvature_structure_validation,
        plot_price_series,
        print_stylized_facts_report,
        return_autocorrelation,
        stylized_facts_fidelity,
        volatility_clustering,
    )


def test_bcf_exports() -> None:
    from geom_herd.bcf import (  # noqa: F401
        AgentPersona,
        compute_fidelity,
        fit_bcf_scaling_law,
        get_dimensions_at_k,
        run_bcf_sweep,
    )


def test_neural_exports() -> None:
    from geom_herd.neural import (  # noqa: F401
        HAS_TORCH,
        Transformer,
        TransformerConfig,
    )

    if HAS_TORCH:
        from geom_herd.neural import CurvatureConditionedTransformer  # noqa: F401


def test_data_exports() -> None:
    from geom_herd.data import (  # noqa: F401
        AdapterMode,
        BarData,
        BaseAdapter,
        CoinglassAdapter,
        DataAdapter,
        DiskCache,
        FundingData,
        LiquidationData,
        NansenClient,
        OpenInterestData,
        TOKENS,
        fetch_hourly_klines_usdt,
    )


def test_trading_exports() -> None:
    from geom_herd.trading import (  # noqa: F401
        AccountState,
        Fill,
        MarketSnapshot,
        Order,
        OrderResult,
        PaperBroker,
        Position,
        PositionSide,
        RiskConfig,
        RiskDecision,
        RiskGate,
        Severity,
        Side,
        Violation,
    )
