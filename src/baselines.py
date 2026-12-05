"""Reference scores that require no learned relationship with predictors."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray


TENURE = "Tenure rule"
RANDOM = "Random contact"


def reference_scores(features: pd.DataFrame) -> dict[str, NDArray[np.float64]]:
    """Score the tenure rule and give all customers the same random-contact rank."""
    if "MonthsInService" not in features.columns:
        raise ValueError("The tenure rule requires MonthsInService")
    in_window = features["MonthsInService"].between(11, 12).fillna(False)
    return {
        TENURE: in_window.to_numpy(dtype=float),
        RANDOM: np.zeros(len(features)),
    }
