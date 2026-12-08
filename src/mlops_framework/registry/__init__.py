"""Model-registry commands: overview and the one-off champion bootstrap (brief section 7)."""

from mlops_framework.registry.service import (
    REFERENCE_MAE_TAG,
    REFERENCE_MONTH_TAG,
    ChampionExistsError,
    PromotionRefusedError,
    bootstrap_champion,
    promote_version,
    registry_overview,
)

__all__ = [
    "REFERENCE_MAE_TAG",
    "REFERENCE_MONTH_TAG",
    "ChampionExistsError",
    "PromotionRefusedError",
    "bootstrap_champion",
    "promote_version",
    "registry_overview",
]
