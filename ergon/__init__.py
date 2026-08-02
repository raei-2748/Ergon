"""Ergon: a compact, reproducible cap-versus-swap research pipeline."""

from .config import ResearchConfig
from .data import DataAudit, audit_prices
from .analysis import Calibration, StudyOutputs, run_study
from .contemporary import ObservedContractQuote, load_observed_base_quote
from .reporting import publish_study, verify_manifest

__all__ = [
    "Calibration",
    "DataAudit",
    "ObservedContractQuote",
    "ResearchConfig",
    "StudyOutputs",
    "audit_prices",
    "load_observed_base_quote",
    "publish_study",
    "run_study",
    "verify_manifest",
]
