"""Keep tests independent of the developer's real .env file and exported keys."""

from __future__ import annotations

import pytest

from shared.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without this, real keys could reach tests and change which providers are configured.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
