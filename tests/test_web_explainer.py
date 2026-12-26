import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).parents[1] / "web" / "explainer"
CONTENT = json.loads((HERE / "content.json").read_text())
HTML = (HERE / "dist/explainer.html").read_text()
PAGE = (HERE.parent / "index.html").read_text()


def test_the_rendered_math_is_up_to_date():
    """If this fails: cd web/explainer && node build.mjs, then uv run python web/build.py."""
    names = ["content.json", "sections.html", "diagram.json", "../../results/observer.json"]
    text = "\0".join((HERE / n).read_text() for n in names)
    stamp = json.loads((HERE / "dist/math.json").read_text())["stamp"]
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == stamp


def test_every_symbol_and_equation_is_complete():
    for name, s in CONTENT["symbols"].items():
        assert s["tex"] and s["name"] and s["text"], name
        if "space" in s and "\\mathbb{R}" in s["space"] and name not in {"skew", "I3", "zero"}:
            assert s.get("unit"), name
    for name, e in CONTENT["equations"].items():
        assert e["unit"] and "paper" in e, name
        for used in re.findall(r"@([a-zA-Z]+\d?)", e["tex"]):
            assert used in CONTENT["symbols"], (name, used)
    drawn = [s["tex"] for s in CONTENT["symbols"].values()]
    assert len(set(drawn)) == len(drawn)  # one symbol, one meaning


def test_no_raw_latex_and_no_network():
    text = re.sub(r"<annotation.*?</annotation>", "", HTML, flags=re.S)
    text = re.sub(r"<[^>]*>", "", text)
    assert not re.search(r"\\[a-z]+|\$|@[a-zA-Z]|\{\{", text)
    assert "katex-error" not in PAGE
    assert "<math" in HTML  # for screen readers
    assert not re.search(r"url\((?!data:)", (HERE / "dist/katex.css").read_text())
    assert not re.search(r"<(script|link|img)[^>]+(src|href)=\"https?:", PAGE)


def test_ids_are_unique_and_links_lead_somewhere():
    body = PAGE[PAGE.index("<body>") : PAGE.index("<script>")]
    ids = re.findall(r'\sid="([^"]+)"', body)
    assert len(ids) == len(set(ids))
    for target in re.findall(r'href="#([^"]+)"', body):
        assert target in ids, target


def test_numbers_in_the_text_come_from_the_results():
    row = json.loads((HERE / "../../results/observer.json").read_text())["rk4"]
    mo, nemo = (row[n]["tests 1-3"][0] for n in ("mo", "thesis"))
    assert f"{mo:.2f}&nbsp;N" in HTML and f"{nemo:.3f}&nbsp;N" in HTML
