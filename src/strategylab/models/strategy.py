
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .features import FeatureSet
from .identity import StrategyIdentity
from .market import MarketConfiguration
from .parameters import ParameterInstance, ParameterSpace
from .rules import RuleSet
from .state import StrategyState


class Strategy(BaseModel):
    model_config = ConfigDict(frozen=True)

    identity: StrategyIdentity
    features: FeatureSet
    state: StrategyState
    rules: RuleSet
    parameters: ParameterInstance
    parameter_space: ParameterSpace
    market: MarketConfiguration
    description: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_strategy(self):
        self.parameter_space.validate_instance(self.parameters)
        return self

    @property
    def strategy_id(self) -> str:
        return self.identity.strategy_id

    @property
    def version(self) -> int:
        return self.identity.version

    @property
    def reference(self) -> str:
        return str(self.identity.reference)
