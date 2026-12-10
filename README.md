# EvoQuant Strategy Lab

A Python library for modelling, validating, and evaluating quantitative trading strategies. It provides immutable strategy and market models, feature and rule engines, point-in-time alignment, and strategy construction and validation utilities.

## Requirements

- Python 3.12 or newer

## Installation

Create and activate a virtual environment, then install the project with its development dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The editable install includes Pydantic and `tzdata`; the `dev` extra adds pytest.

## Quick start

`StrategyBuilder` allocates an identity, creates a validated `Strategy`, and runs cross-component checks before returning it:

```python
from strategylab.engines.strategy_builder import StrategyBuilder
from strategylab.models.features import FeatureSet, TimeframeSpec
from strategylab.models.market import (
    AssetSpec,
    AssetType,
    DataSpecification,
    MarketConfiguration,
    MarketVenue,
    TimestampConvention,
    TradingSession,
)
from strategylab.models.parameters import (
    ParameterDefinition,
    ParameterInstance,
    ParameterSpace,
    ParameterType,
)
from strategylab.models.rules import RuleSet
from strategylab.models.state import StrategyState

parameter_space = ParameterSpace(
    space_id="PS-DEFAULT",
    definitions=(
        ParameterDefinition(
            name="period",
            data_type=ParameterType.INTEGER,
            minimum=1,
            maximum=100,
        ),
    ),
    constraints=(),
)

market = MarketConfiguration(
    assets=(
        AssetSpec(
            asset_id="EXAMPLE",
            symbol="EXAMPLE",
            asset_type=AssetType.INDEX,
            venue_id="EXCHANGE",
            quote_currency="USD",
        ),
    ),
    venues=(MarketVenue(venue_id="EXCHANGE", name="Example Exchange", timezone="UTC"),),
    timeframe=TimeframeSpec(interval="1h"),
    base_currency="USD",
    session=TradingSession(
        timezone="UTC",
        open_time="09:30:00",
        close_time="16:00:00",
    ),
    data_spec=DataSpecification(
        timestamp_convention=TimestampConvention.CANDLE_CLOSE,
    ),
)

strategy = StrategyBuilder().build(
    features=FeatureSet(features=()),
    state=StrategyState(),
    rules=RuleSet(rules=()),
    parameters=ParameterInstance(values={"period": 20}),
    parameter_space=parameter_space,
    market=market,
    name="Example strategy",
)

print(strategy.reference)
```

## Main components

- `strategylab.models` defines the Pydantic models for strategy identity, features, rules, parameters, market configuration, and state.
- `strategylab.engines` provides strategy building, feature computation, feature-series alignment, market-data resampling, and rule evaluation.
- `strategylab.validation` checks parameter constraints and cross-references between strategy components.

## Tests

Run the complete test suite:

```powershell
python -m pytest
```

Run a focused test module:

```powershell
python -m pytest tests/unit/test_strategy.py -q
```

## License

MIT
