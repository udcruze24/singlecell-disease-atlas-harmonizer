"""Unit tests for configuration loading and Pydantic validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from atlas_harmonizer.config import (
    PipelineConfig,
    QCConfig,
    SCVIConfig,
    TargetScorecardConfig,
    load_config,
)


def test_default_config():
    """Verify default parameters match roadmap guidelines."""
    cfg = PipelineConfig()
    assert cfg.project_name == "hlca_fibrosis_atlas"
    assert cfg.qc.min_genes == 300
    assert cfg.qc.max_pct_mt == 15.0
    assert cfg.scvi.n_latent == 30
    assert cfg.scvi.gene_likelihood == "nb"
    assert cfg.target_scorecard.w_specificity == 0.35


def test_load_yaml_config(temp_atlas_config: Path):
    """Verify loading from YAML file."""
    cfg = load_config(temp_atlas_config)
    assert cfg.project_name == "test_run_atlas"
    assert cfg.qc.min_genes == 20
    assert cfg.scvi.n_latent == 8
    assert cfg.target_scorecard.top_n_candidates == 5


def test_validation_constraints():
    """Verify invalid parameters raise ValidationError."""
    with pytest.raises(ValidationError):
        QCConfig(max_pct_mt=120.0)

    with pytest.raises(ValidationError):
        SCVIConfig(n_latent=2)  # ge=5

    with pytest.raises(ValidationError):
        TargetScorecardConfig(w_specificity=1.5)  # le=1.0
