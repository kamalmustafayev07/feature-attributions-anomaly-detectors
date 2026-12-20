"""DEV, our simple baseline. It ranks features by how far they are from normal and ignores the detector."""

from __future__ import annotations

import numpy as np

from opssat_xai.contracts import check_attribution, check_matrix


class DevExplainer:
    """Ranks features by their distance from the nominal mean."""

    name = "dev"
    method = "dev"

    def attribute(self, X: np.ndarray, row_ids: np.ndarray | None = None) -> np.ndarray:
        """Absolute value of each scaled feature."""
        X = check_matrix(X)
        return check_attribution(np.abs(X), X)
