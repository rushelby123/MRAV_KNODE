"""Colours of the page: light by default, dark only by choice, contrast measured in both."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CSS = (ROOT / "web/template.html").read_text()
SOURCES = [
    *(ROOT / "web").glob("*.js"),
    *(ROOT / "web/explainer").glob("*.js"),
    *(ROOT / "web/explainer").glob("*.css"),
    ROOT / "web/template.html",
]


def variables(selector: str) -> dict[str, str]:
    body = re.search(re.escape(selector) + r" \{(.*?)\n\}", CSS, re.S).group(1)
    return dict(re.findall(r"--([\w-]+): ([^;]+);", body))


INKS = ["ink", "ink-2", "real", "physics", "learned", "linear", "residual"]
LIGHT = variables(":root")
THEMES = {"light": LIGHT, "dark": LIGHT | variables(':root[data-theme="dark"]')}


def colour(theme: dict, name: str) -> str:
    value = theme[name]
    link = re.fullmatch(r"var\(--([\w-]+)\)", value)
    return colour(theme, link.group(1)) if link else value


def luminance(code: str) -> float:
    parts = [int(code[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("name", THEMES)
@pytest.mark.parametrize("ink", INKS)
@pytest.mark.parametrize("ground", ["page", "surface", "flat"])
def test_text_has_enough_contrast(name, ink, ground):
    theme = THEMES[name]
    assert contrast(colour(theme, ink), colour(theme, ground)) >= 4.5


@pytest.mark.parametrize("name", THEMES)
def test_warning_and_focus(name):
    theme = THEMES[name]
    assert contrast(theme["warn"], theme["warn-bg"]) >= 4.5
    assert contrast(theme["focus"], theme["page"]) >= 3


def test_palette_of_the_revision():
    asked = {"physics": "#b4500f", "learned": "#1a5fc4", "residual": "#b0246c"}
    asked |= {"ink": "#1b1f24", "ink-2": "#5d6670", "page": "#ffffff"}
    assert {k: LIGHT[k] for k in asked} == asked


def test_dark_is_a_choice_of_the_reader():
    for path in SOURCES:
        assert "prefers-color-scheme" not in path.read_text(), path.name
    assert 'localStorage.getItem("theme") === "dark"' in CSS
