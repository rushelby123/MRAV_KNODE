"""Block diagrams of the page: the data in diagram.json and the geometry of its layouts."""

import json
import re
import shutil
import subprocess
from itertools import combinations
from pathlib import Path

import pytest

EXPLAINER = Path(__file__).parents[1] / "web" / "explainer"
DATA = json.loads((EXPLAINER / "diagram.json").read_text())
SYMBOLS = json.loads((EXPLAINER / "content.json").read_text())["symbols"]
# The screens of the page: a block links to the one that explains it, if it is there.
SECTIONS = {
    "data",
    "training",
    "flight",
    "observer",
    "physics-model",
    "reality",
    "network",
    "knode",
}
STATUS = {"measured", "estimated", "predicted", "observed", "commanded", "unknown"}
STATUS |= {"optional", "training"}
KINDS = {"block", "integrator", "store", "mux", "sum", "gain", "switch"}
# viewBox of the wide training view before the revision (commit f79741b).
OLD_WIDTH, OLD_HEIGHT = 1000, 540
# The true quantities, known to nobody: @x, but not @xbar, @xhat or @xdot.
TRUE = r"@(x|v|R|u|gamma|gammai)\b"
WRENCH = r"@(we|fe|taue)\b"

VIEWS = ["training", "flight", "observer"]
LAYOUTS = [(v, name) for v in VIEWS for name in ("wide", "tall")]


def blocks(view):
    return {b["id"]: b for b in DATA["views"][view]["blocks"]}


def wires(view):
    return {w["id"]: w for w in DATA["views"][view]["wires"]}


def segments(points):
    return list(zip(points, points[1:], strict=False))


def box(at):
    """Bounding box (x0, y0, x1, y1) of a block."""
    if "r" in at:
        return at["cx"] - at["r"], at["cy"] - at["r"], at["cx"] + at["r"], at["cy"] + at["r"]
    return at["x"], at["y"], at["x"] + at["w"], at["y"] + at["h"]


def on_border(point, at):
    x, y = point
    if "r" in at:
        return abs((x - at["cx"]) ** 2 + (y - at["cy"]) ** 2 - at["r"] ** 2) < 1e-6
    x0, y0, x1, y1 = box(at)
    return x0 <= x <= x1 and y0 <= y <= y1 and (x in (x0, x1) or y in (y0, y1))


def enters(segment, at):
    """True if a horizontal or vertical segment runs through the inside of a block."""
    (ax, ay), (bx, by) = segment
    x0, y0, x1, y1 = box(at)
    return min(ax, bx) < x1 and max(ax, bx) > x0 and min(ay, by) < y1 and max(ay, by) > y0


def on_segment(point, segment):
    (ax, ay), (bx, by) = segment
    x, y = point
    return min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by)


def net(wire):
    """Wires of one net carry the same signal: they may share a path."""
    return wire.get("net", wire["id"])


@pytest.mark.parametrize("view", VIEWS)
def test_wires_connect_blocks_and_are_described(view):
    for wire in wires(view).values():
        assert wire["from"] in blocks(view) and wire["to"] in blocks(view), wire["id"]
        for key in ("tex", "meaning", "unit"):
            assert wire[key].strip(), (wire["id"], key)
        assert wire["status"] in STATUS, wire["id"]
        assert wire["style"] in {"signal", "gradient", "dashed"}, wire["id"]


@pytest.mark.parametrize("view", VIEWS)
def test_blocks_order_and_symbols(view):
    data = DATA["views"][view]
    ids = [b["id"] for b in data["blocks"]] + [w["id"] for w in data["wires"]]
    assert len(ids) == len(set(ids))
    assert sorted(data["order"]) == sorted(ids)
    for block in data["blocks"]:
        assert block["name"] and block["role"], block["id"]
        assert block["kind"] in KINDS
        assert block["where"] in {"world", "software"}
        assert block["color"] in {"real", "physics", "learned", "none"}
        assert block["section"] in SECTIONS
    assert list(DATA["views"]) == VIEWS
    for item in data["blocks"] + data["wires"]:
        for name in re.findall(r"@([a-zA-Z]+\d?)", json.dumps(item)):
            assert name in SYMBOLS, (item["id"], name)


@pytest.mark.parametrize("view,name", LAYOUTS)
def test_geometry(view, name):
    layout = DATA["views"][view]["layouts"][name]
    width, height = layout["viewBox"]
    assert set(layout["blocks"]) == set(blocks(view))
    assert set(layout["wires"]) == set(wires(view))
    for a, b in combinations(layout["blocks"].values(), 2):
        assert not enters(((box(a)[0], box(a)[1]), (box(a)[2], box(a)[1])), b)
        assert not enters(((box(a)[0], box(a)[3]), (box(a)[2], box(a)[3])), b)
    for key, wire in wires(view).items():
        geometry = layout["wires"][key]
        points = geometry["points"]
        # Every wire is labelled, unless the block it leaves already says what it carries: the
        # signal bar, the model terms and the switch.
        assert "label" in geometry or wire["from"] in {"bus", "bar", "terms", "switch"}, key
        assert "sign" in geometry or "sign" not in wire, key
        if "words" in wire:
            assert geometry["show"] in {"words", "both", "stack"}, f"{key}: words not drawn"
        else:
            assert geometry.get("show", "tex") == "tex", key
        assert all(0 <= x <= width and 0 <= y <= height for x, y in points), key
        for (ax, ay), (bx, by) in segments(points):
            assert (ax == bx) != (ay == by), f"{key}: not horizontal or vertical"
        assert on_border(points[0], layout["blocks"][wire["from"]]), f"{key}: start"
        assert on_border(points[-1], layout["blocks"][wire["to"]]), f"{key}: end"
        for point, end in ((points[0], wire["from"]), (points[-1], wire["to"])):
            at = layout["blocks"][end]
            if blocks(view)[end]["kind"] in ("gain", "switch"):
                # A triangle or a contact is touched only in the middle of a side.
                x0, y0, x1, y1 = box(at)
                down = at.get("dir") == "down"
                assert point[0 if down else 1] == (x0 + x1 if down else y0 + y1) / 2, key
        for block, at in layout["blocks"].items():
            for segment in segments(points):
                assert not enters(segment, at), f"{key} crosses {block}"


@pytest.mark.parametrize("view,name", LAYOUTS)
def test_crossings_overlaps_and_dots(view, name):
    layout = DATA["views"][view]["layouts"][name]
    paths = {k: segments(layout["wires"][k]["points"]) for k in wires(view)}
    crossings = set()
    for a, b in combinations(wires(view).values(), 2):
        if net(a) == net(b):
            assert a["from"] == b["from"], "one net, one source"
            continue
        for s in paths[a["id"]]:
            for t in paths[b["id"]]:
                flat_s, flat_t = s[0][1] == s[1][1], t[0][1] == t[1][1]
                if flat_s != flat_t:
                    h, v = (s, t) if flat_s else (t, s)
                    x, y = v[0][0], h[0][1]
                    if on_segment((x, y), h) and on_segment((x, y), v):
                        ends = (h[0][0], h[1][0]), (v[0][1], v[1][1])
                        assert x not in ends[0] and y not in ends[1], (a["id"], b["id"], x, y)
                        crossings.add((x, y))
                else:
                    line, along = (1, 0) if flat_s else (0, 1)
                    low = max(min(s[0][along], s[1][along]), min(t[0][along], t[1][along]))
                    high = min(max(s[0][along], s[1][along]), max(t[0][along], t[1][along]))
                    assert s[0][line] != t[0][line] or low > high, f"{a['id']} over {b['id']}"
    assert len(crossings) <= 1, crossings
    for dot in layout["dots"]:
        through = [
            w for w in wires(view).values() if any(on_segment(dot, s) for s in paths[w["id"]])
        ]
        assert len(through) >= 2 and len({net(w) for w in through}) == 1, dot


def test_training_view_says_what_learns():
    b, w = blocks("training"), wires("training")
    assert b["ftilde"]["locked"]
    assert [line["text"] for line in b["ftilde"]["lines"] if "text" in line] == ["not trained"]
    gradients = [x for x in w.values() if x["style"] == "gradient"]
    assert [(x["from"], x["to"]) for x in gradients] == [("loss", "phitheta")]
    assert "reads only the velocities" in b["phitheta"]["role"]


def test_comparison_is_between_flight_and_prediction():
    b, w = blocks("training"), wires("training")
    into = sorted((x for x in w.values() if x["to"] == "compare"), key=lambda x: x["sign"])
    assert [(x["sign"], x["status"]) for x in into] == [("+", "estimated"), ("-", "predicted")]
    flight, prediction = into[0]["tex"], into[1]["tex"]
    assert re.search(r"@(xbar|vbar)\b", flight) and not re.search(r"@(xhat|vhat)\b", flight)
    assert re.search(r"@(xhat|vhat)\b", prediction) and not re.search(r"@(xbar|vbar)\b", prediction)
    for item in (b["compare"], w["error"]):
        assert re.search(r"@(xbar|vbar)\b.* - @(xhat|vhat)\b", item["tex"]), item["id"]


@pytest.mark.parametrize("view", VIEWS)
def test_the_true_state_never_enters_the_software(view):
    b = blocks(view)
    for wire in wires(view).values():
        if b[wire["to"]]["where"] == "software":
            tex = wire["tex"] + wire.get("label", {}).get("tex", "")
            assert not re.search(TRUE, tex), wire["id"]
    for block in b.values():
        if block["where"] == "software":
            drawn = [line.get("tex", "") for line in block.get("lines", [])]
            assert not re.search(TRUE, " ".join([block.get("tex", ""), *drawn])), block["id"]


@pytest.mark.parametrize("view", VIEWS)
def test_external_wrench_enters_only_the_real_drone(view):
    b = blocks(view)
    for wire in wires(view).values():
        if re.search(WRENCH, wire["tex"]):
            assert (wire["from"], wire["to"]) == ("push", "drone"), wire["id"]
            assert b["drone"]["where"] == "world" and wire["status"] == "unknown"
    for block in b.values():
        if block["where"] == "software":
            assert not re.search(WRENCH, json.dumps(block)), block["id"]


def test_training_flights_have_no_push():
    drone = blocks("training")["drone"]
    assert r"@we = \mathbf{0}" in [line.get("tex") for line in drone["lines"]]
    assert any(line.get("text") == "nobody pushes" for line in drone["lines"])


@pytest.mark.parametrize("view", VIEWS)
def test_estimator_says_it_is_assumed_perfect(view):
    estimator = blocks(view)["estimator"]
    assert estimator["dashed"]
    assert "assumed perfect here" in " ".join(line.get("text", "") for line in estimator["lines"])
    assert "assumed perfect here" in estimator["ref"]  # wherever another block mentions it
    assert "no sensor model and no EKF" in estimator["role"]


def test_observer_is_never_named_alone():
    keys = {"title", "name", "role", "meaning", "words", "ref", "text"}

    def texts(value, key=""):
        if isinstance(value, dict):
            return [t for k, v in value.items() for t in texts(v, k)]
        if isinstance(value, list):
            return [t for v in value for t in texts(v, key)]
        return [value] if key in keys and isinstance(value, str) else []

    code = (EXPLAINER / "diagram.js").read_text()
    shown = re.findall(r'"([^"\n]*observer[^"\n]*)"', code, flags=re.I)
    for text in texts(DATA["views"]) + shown:
        assert not re.search(r"(?<!wrench )observer", text, flags=re.I), text


def test_flight_software_reads_estimates_only():
    b, w = blocks("flight"), wires("flight")
    into_software = [x for x in w.values() if b[x["to"]]["where"] == "software"]
    crossing = {x["id"] for x in into_software if b[x["from"]]["where"] == "world"}
    assert crossing == {"sensors", "speeds"}  # through the two measurement blocks
    assert {w[k]["to"] for k in crossing} == {"estimator", "thrust"}
    assert sorted(x["from"] for x in w.values() if x["to"] == "observer") == ["estimator", "thrust"]
    assert [x["from"] for x in w.values() if x["to"] == "drone"] == ["controller", "push"]
    assert (w["possible"]["status"], w["possible"]["style"]) == ("optional", "dashed")
    assert r"@fhat = @ftilde + @phitheta" in [line["tex"] for line in b["observer"]["lines"]]


def test_observer_signs():
    b, w = blocks("observer"), wires("observer")

    def into(block):
        return {x["from"]: x.get("sign") for x in w.values() if x["to"] == block}

    # rho = M vbar; wehat = K_I (rho - rhohat)
    assert into("mass") == {"estimator": None} and "@rho := @M\\,@vbar" == b["mass"]["tex"]
    assert into("minus") == {"mass": "+", "integrator": "-"}
    assert into("gain") == {"minus": None} and into("output") == {"gain": None}
    # rhohat' = -h + G gammabar + wehat + [M phitheta]
    assert into("forces") == {"terms": "+", "gain": "+", "switch": "+"}
    assert into("integrator") == {"forces": None}
    assert w["known"]["tex"] == r"-@h(@vbar) + @G(@Rbar)\,@gammabar"
    assert [b[k]["lines"][0].get("text") for k in ("integrator",)] == ["1/s"]


def test_the_switch_cuts_the_learned_branch_only():
    b, w = blocks("observer"), wires("observer")
    assert b["switch"]["initial"] == "mo"
    off = {k for k, x in (b | w).items() if x.get("branch") == "nemo"}
    assert off == {"bar_phi", "phitheta", "learned_acc", "massnet", "learned_force", "switched"}
    # Every path from the network to the model goes through the switch.
    assert [x["to"] for x in w.values() if x["from"] == "phitheta"] == ["massnet"]
    assert [x["to"] for x in w.values() if x["from"] == "massnet"] == ["switch"]
    for layout in ("wide", "tall"):
        assert "words" in DATA["views"]["observer"]["layouts"][layout]["blocks"]["switch"]
    code = (EXPLAINER / "diagram.js").read_text()
    for text in ("MO: without the learned part", "NeMO: with it", "diagramswitch", "diagramdrawn"):
        assert text in code


@pytest.mark.parametrize("view", VIEWS)
def test_steps(view):
    data = DATA["views"][view]
    b = blocks(view)
    items = data["blocks"] + data["wires"] + data["regions"]
    steps = {item["step"] for item in items}
    assert steps == set(range(1, max(steps) + 1)) and 3 <= max(steps) <= 6
    for wire in data["wires"]:
        assert wire["step"] >= max(b[wire["from"]]["step"], b[wire["to"]]["step"]), wire["id"]
    # Each step adds something that is drawn.
    assert {w["step"] for w in data["wires"]} == steps


def test_lines_are_thin_at_rest():
    css = re.sub(r"/\*.*?\*/", "", (EXPLAINER / "diagram.css").read_text(), flags=re.S)
    at_rest = []
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        # .dg-hit is the invisible area that receives the pointer, or the halo of the focus.
        if ".dg-hit" in selector:
            continue
        for width in re.findall(r"stroke-width:\s*([\d.]+)", body):
            assert float(width) <= 1.5, selector
            if not re.search(r":hover|:focus|\.dg-selected", selector):
                at_rest.append(float(width))
    assert at_rest and max(at_rest) <= 1
    # Widths in px, whatever the size of the drawing, and none set by the drawing code.
    assert css.count("vector-effect: non-scaling-stroke") >= 2
    code = (EXPLAINER / "diagram.js").read_text()
    assert "stroke-width" not in code and '"dg-hit hit"' in code


@pytest.mark.parametrize("view", VIEWS)
def test_wide_layout_suits_a_screen(view):
    width, height = DATA["views"][view]["layouts"]["wide"]["viewBox"]
    assert width == 1160 and height <= 480


def test_training_view_is_less_tall():
    width, height = DATA["views"]["training"]["layouts"]["wide"]["viewBox"]
    assert height / width <= 0.75 * OLD_HEIGHT / OLD_WIDTH


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_drawing_code_loads():
    code = f"console.log(typeof require({json.dumps(str(EXPLAINER / 'diagram.js'))}).create)"
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "function"
