import pytest

from app.config import Env, Settings
from app.extractors import ExtractorRegistry


def test_env_treats_empty_as_absent():
    env = Env({"A": "", "B": " x ", "N": "bad", "F": "false", "L": "a, b ,,c"})
    assert env.str("A", "dflt") == "dflt" and env.str("B") == "x"
    assert env.int("N", 7) == 7
    assert env.bool("F", True) is False and env.bool("MISSING", True) is True
    assert env.list("L") == ["a", "b", "c"]


def test_settings_from_env_defaults_and_overrides():
    s = Settings.from_env({"GITHUB_REPOS": "a/b,c/d", "PORTFOLIO_WEBSITE_REPO": "Me/Site", "GITHUB_TOKEN": ""})
    assert s.github_repos == ["a/b", "c/d"] and s.github_token is None
    assert s.website_url == "https://me.github.io/Site/"
    assert s.rebuild_on_startup is True


def test_settings_is_frozen():
    with pytest.raises(Exception):
        Settings().chunk_words = 1


def test_registry_dispatch_and_html_strips_scripts(tmp_path):
    reg = ExtractorRegistry()
    html = tmp_path / "a.html"
    html.write_text("<html><style>.x{}</style><script>var a=1</script><body><p>Hello</p></body></html>")
    assert reg.extract(html) == "Hello"
    assert reg.supports("x.PDF") and reg.supports("r.md") and not reg.supports("p.jpeg")
    with pytest.raises(ValueError):
        reg.extract(tmp_path / "p.jpeg")
