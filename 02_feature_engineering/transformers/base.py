from abc import ABC, abstractmethod
import pandas as pd

class BaseTransformer(ABC):
    """Abstract base class for all feature transformers."""
    
    def __init__(self, household_config: dict = None, **params):
        self.household_config = household_config or {}
        self.params = params

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies the transformation to the DataFrame."""
        pass