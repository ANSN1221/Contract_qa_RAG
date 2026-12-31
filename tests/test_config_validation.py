"""配置校验回归：缺失向量地址、非有限权重与双零权重都必须显式报错。"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from contract_qa.config import ConfigError, get_settings


def _get_settings(extra: dict[str, str]):
    with (
        patch.dict(os.environ, extra, clear=True),
        patch("contract_qa.config.load_env", return_value={}),
    ):
        return get_settings()


def test_embedding_requires_both_key_and_base_url():
    assert _get_settings({"EMBEDDING_API_KEY": "k"}).has_embedding is False
    assert _get_settings({"EMBEDDING_BASE_URL": "https://example.com/v1"}).has_embedding is False
    assert (
        _get_settings(
            {
                "EMBEDDING_API_KEY": "k",
                "EMBEDDING_BASE_URL": "https://example.com/v1",
            }
        ).has_embedding
        is True
    )


@pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "-inf"])
def test_non_finite_weights_are_rejected(raw: str):
    with pytest.raises(ConfigError, match="有限数字"):
        _get_settings({"BM25_WEIGHT": raw})


def test_both_weights_zero_is_rejected():
    with pytest.raises(ConfigError, match="不能同时为 0"):
        _get_settings({"BM25_WEIGHT": "0", "DENSE_WEIGHT": "0"})


def test_single_channel_zero_weight_still_allowed():
    settings = _get_settings({"DENSE_WEIGHT": "0"})
    assert settings.dense_weight == 0.0
    assert settings.bm25_weight == 1.0
