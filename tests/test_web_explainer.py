import base64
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
    names += [f"../../results/{n}.json" for n in ("observer", "talk", "lab", "noise_gain")]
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
    """Screen 14: this project's errors, and under them the gain of Table II of the paper."""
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
    mo, nemo = 434.9977, 69.1641
    published = re.search(r'class="published">(.*?)</p>', screen).group(1)
    percent = round(100 * (1 - nemo / mo))
    assert re.sub(r"<[^>]+>", "", published) == (
        f"In the paper: total error {percent}% lower (Table II, MG-1)"
    )
    assert f"The sums of the four scenarios are {mo:.1f} and {nemo:.1f}." in screen
    assert "simulated" in screen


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
    # The closing screen has a limit of its own.
    del counts["closing"]
    assert len(counts) == 14
    assert max(counts.values()) <= 35, counts
    assert sum(counts.values()) <= 350, counts


def test_the_closing_screen():
    closing = dict(SCREEN.findall(HTML))["closing"]
    text = " ".join(re.sub(r"<[^>]+>", " ", closing).split())
    for line in (
        "What I take from it",
        "My part: all of the code, and most of the writing of the paper. Equal first author with "
        "Ayham Alharbat.",
        "Result. Learning the model error removes most of the false push.",
        "Limit. Everything here is simulated, and sensor noise is still the weak point.",
        "Next. Real flight data, and a gain chosen for real sensors.",
        "Paper arXiv 2504.08156",
        "Code github.com/rushelby123/MRAV_KNODE",
        "Gabriele Ruscelli, github.com/rushelby123",
    ):
        assert line in text
    assert '<a href="https://github.com/rushelby123">github.com/rushelby123</a>' in closing
    # The words the author dictated need this much.
    assert visible_words(closing) <= 73
    # No e-mail address, no phone number, no field left to fill in.
    assert not re.search(r"@|mailto:|tel:|\+\d|\d[\d ()-]{6,}\d", closing)
    assert not re.search(r'<(\w+)\b[^>]*>\s*</\1>|(href|src)=""|TODO|\.\.\.|\[\s*\]|_{3}', closing)
    assert "data-step" not in closing and "<figure" not in closing


def test_the_short_path_is_marked_on_the_screens():
    marked = re.findall(r'<section id="([\w-]+)" class="screen[^"]*" data-short', HTML)
    assert marked == ["problem", "reality", "knode", "training", "predict", "wrench", "closing"]


def test_the_thumbnails_of_the_overview_are_up_to_date():
    stamp = hashlib.sha256((HERE / "dist/explainer.html").read_bytes()).hexdigest()[:16]
    assert (HERE / "thumbs/stamp.txt").read_text().strip() == stamp, (
        "The pictures of the overview are old: uv run python web/build.py, then "
        "node web/explainer/thumbs.mjs (with PLAYWRIGHT set), then build.py again."
    )
    pictures = {p.stem: p for p in (HERE / "thumbs").glob("*.webp")}
    assert set(pictures) == {name for name, _ in SCREEN.findall(HTML)} | {"simulator"}
    data = json.loads(re.search(r"const THUMBS = (\{.*?\});\n", PAGE).group(1))
    for name, path in pictures.items():
        assert path.stat().st_size <= 10_000, name
        assert base64.b64decode(data[name].split(",")[1]) == path.read_bytes(), name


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
    assert names[-5:] == ["training", "predict", "observer", "wrench", "closing"]
    assert PAGE.index('<section id="wrench"') < PAGE.index('id="simulator"')
    assert PAGE.index('id="simulator"') < PAGE.index('<section id="closing"')


def test_the_difference_of_the_residuals_is_shown_to_scale():
    """Screen 8: the strip holds missing minus learned, and says how small it is."""
    r = json.loads((HERE / "../../results/talk.json").read_text())["residual"]
    difference = [a - b for a, b in zip(r["true"], r["learned"], strict=True)]
    # The strip shows all of it, on an axis that is not much wider than it needs.
    assert 0.0005 < max(map(abs, difference)) <= 0.001
    rms = (sum(d * d for d in difference) / len(difference)) ** 0.5
    assert rms == pytest.approx(r["left"][0], rel=0.1)
    factor = float(f"{r['missing'][0] / r['left'][0]:.2g}")
    assert factor == 490
    screen = dict(SCREEN.findall(HTML))["network"]
    assert f"about {factor:g} times smaller" in screen
    # The axis of the plot above ends at 0.3, that of the strip at 0.001.
    assert max(map(abs, r["true"] + r["learned"])) == pytest.approx(0.27, abs=0.01)
    assert "scale 300 times finer" in screen
    assert 'id="plot-difference"' in screen
    script = (HERE / "explainer.js").read_text()
    assert "limit: 0.001" in script and "missing[0] / left[0]" in script


def test_the_label_of_nemo_takes_its_number_from_the_setup():
    data = json.loads(re.search(r"const DATA = (.*?);\n</script>", PAGE, re.S).group(1))
    assert round(100 * (1 + data["experiments"][0]["setup"]["errors"]["mass"])) == 85
    script = (HERE / "flights.js").read_text()
    assert "100 * (1 + DATA.experiments[0].setup.errors.mass)" in script
    assert "reads ${share}: the model believes ${share} of the mass" in script
    assert "85" not in script


def test_the_symbols_of_the_two_sums_have_words():
    """Screens 7 and 9 stand alone: every term has its words, and no other equation."""
    words = {
        name: re.findall(r"\\text\{([^}]*)\}", CONTENT["equations"][name]["tex"])
        for name in ("reality", "knode")
    }
    assert words["reality"] == ["real drone", "physics", "missing"]
    assert words["knode"] == ["physics + learned", "physics", "learned", "real drone"]
    screens = dict(SCREEN.findall(HTML))
    visible = re.sub(r"<details.*?</details>", "", screens["knode"], flags=re.S)
    assert re.findall(r'id="eq-(\w+)"', visible) == ["knode"]
    assert 'aria-label="KNODE model in motion"' in screens["knode"]


def test_terms_have_a_vector():
    drawn = set(re.findall(r'"(\w+)"', (HERE / "drawing.js").read_text()))
    terms = set(re.findall(r"term=(\w+)", json.dumps(CONTENT["equations"])))
    assert terms <= drawn, terms - drawn
