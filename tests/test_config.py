"""CLI/YAML composition tests."""

import pytest
from pydantic import ValidationError

from recon_agent.__main__ import build_config, parse_args


def test_url_override_rederives_implicit_scope(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("target_url: https://old.example.test/\n", encoding="utf-8")

    config = build_config(
        parse_args(["--config", str(path), "--url", "https://new.example.test/"])
    )

    assert config.target_url == "https://new.example.test/"
    assert config.scope.hosts == ["new.example.test"]


def test_invalid_url_override_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("target_url: https://old.example.test/\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        build_config(parse_args(["--config", str(path), "--url", "not-a-url"]))
