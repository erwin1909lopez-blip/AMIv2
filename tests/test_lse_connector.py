"""Tests unitarios para el conector de London Strategic Edge (LSE Data 3.0)."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from ami_research.lse_connector import LSEConnectorError, get_lse_client


def test_get_lse_client_requires_api_key() -> None:
    with patch.dict(os.environ, {"LSE_API_KEY": ""}, clear=False):
        with pytest.raises(LSEConnectorError, match="LSE_API_KEY"):
            get_lse_client()
