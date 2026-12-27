import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

HERE = Path(__file__).parents[1] / "web" / "explainer"
CONTENT = json.loads((HERE / "content.json").read_text())
HTML = (HERE / "dist/explainer.html").read_text()
PAGE = (HERE.parent / "index.html").read_text()


def test_the_rendered_math_is_up_to_date():
    """If this fails: cd web/explainer && node build.mjs, then uv run python web/build.py."""
    names = ["content.json", "sections.html", "diagram.json"]
    names += [f"../../results/{n}.json" for n in ("observer", "talk", "lab")]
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


def test_the_conclusion_shows_the_measured_errors():
    """Screen 14: this project's errors, and beside them those of Table II of the paper."""
    lab = json.loads((HERE / "../../results/lab.json").read_text())["runs"]
    (network, linear) = (
        next(
            r["metrics"]["observer"]["wrench"]
            for r in lab
            if (r["preset"], r["noise"], r["seed"], r["model"]) == ("wrong-parameters", 0, 0, name)
        )
        for name in ("paper", "linear")
    )
    screen = dict(SCREEN.findall(HTML))["wrench"]
    big = [float(n) for n in re.findall(r"<b>([\d.]+) N</b>", screen)]
    assert big[0] == pytest.approx(network["physics"]["force"], rel=0.02)
    assert big[1] == pytest.approx(network["model"]["force"], rel=0.05)
    # "network or linear fit": one number for both.
    assert big[1] == pytest.approx(linear["model"]["force"], rel=0.05)
    # Table II, MG-1, column "All": 434.9977 for MO, 69.1641 for NeMO with alpha = 50.
    published = re.search(r'class="published">(.*?)</p>', screen).group(1)
    assert re.findall(r"\b\d+\b", published) == ["435", "69"]
    assert "Paper" in published and "simulated" in screen


SCREEN = re.compile(r'<section id="([\w-]+)" class="screen[^>]*>(.*?)</section>', re.S)


class Words(HTMLParser):
    """Words a reader sees without opening anything: no notes, no math, no drawings."""

    VOID = {"br", "img", "input", "hr"}

    def __init__(self):
        super().__init__()
        self.stack, self.words = [], []

    def handle_starttag(self, tag, attrs):
        names = (dict(attrs).get("class") or "").split()
        hidden = tag == "details" or bool({"eq", "katex"} & set(names))
        if tag not in self.VOID:
            self.stack.append(hidden)

    def handle_endtag(self, tag):
        if tag not in self.VOID:
            self.stack.pop()

    def handle_data(self, data):
        if not any(self.stack):
            # A decimal number is one word.
            self.words += re.findall(r"\d+\.\d+|[\w'-]*\w[\w'-]*", data)


def visible_words(html: str) -> int:
    parser = Words()
    parser.feed(html)
    return len(parser.words)


def test_screens_are_shown_not_read():
    counts = {name: visible_words(body) for name, body in SCREEN.findall(HTML)}
    assert len(counts) == 14
    assert max(counts.values()) <= 35, counts
    assert sum(counts.values()) <= 350, counts


def test_the_model_is_assembled_before_the_network_and_the_diagrams():
    order = [
        "frames",
        "rotor",
        "allocation",
        "newton",
        "physics-model",
        "reality",
        "network",
        "knode",
    ]
    at = [HTML.index(f'<section id="{name}"') for name in order]
    at.append(HTML.index('id="diagram-training"'))
    assert at == sorted(at)
    # Every symbol of the written-out model was on an earlier screen.
    used = set(re.findall(r"@([a-zA-Z]+\d?)", CONTENT["equations"]["full"]["tex"]))
    sections = (HERE / "sections.html").read_text()
    earlier = sections[sections.index('id="frames"') : sections.index('id="physics-model"')]
    visible = re.sub(r"<details.*?</details>", "", earlier, flags=re.S)
    before = " ".join(
        CONTENT["equations"][name]["tex"] for name in re.findall(r'<eq id="(\w+)"', visible)
    )
    # The left side, and g, m and J, which stand in Newton and Euler with their usual names.
    assert used - set(re.findall(r"@([a-zA-Z]+\d?)", before)) == {"ftilde"}


def test_the_explanation_ends_on_the_wrench():
    names = [name for name, _ in SCREEN.findall(HTML)]
    assert names[-4:] == ["training", "predict", "observer", "wrench"]
    assert PAGE.index('<section id="wrench"') < PAGE.index('id="simulator"')


def test_terms_have_a_vector():
    drawn = set(re.findall(r'"(\w+)"', (HERE / "drawing.js").read_text()))
    terms = set(re.findall(r"term=(\w+)", json.dumps(CONTENT["equations"])))
    assert terms <= drawn, terms - drawn
