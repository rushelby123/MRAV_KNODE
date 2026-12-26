// Block diagrams of the page, drawn from diagram.json: inline SVG for blocks and wires, HTML spans
// for the labels with math (math.json, rendered at build time). Geometry comes from the layouts of
// each view: "wide", or "tall" in a host narrower than 860 px. The drawing keeps its aspect ratio
// and, in a host with a height of its own, fits inside width and height.
//
//   Diagram.create(host, data, math, {view}) -> {select, setSwitch, destroy}
//
// Every block, wire, label and region carries data-step, so that the page can hide what comes
// later. After each redraw the host gets "diagramdrawn"; when the switch changes, "diagramswitch"
// with detail "mo" or "nemo". Listen before create() to catch the first drawing.
//
// Block kinds: block, integrator, store (cylinder), mux (bar), sum (circle), gain (triangle) and
// switch. Gain and switch point right, or down with "dir": "down" in the layout. A block is drawn
// with its name (not if "bare") and its "lines" ({text, icon} or {tex}); "tex" is the equation of
// the panel. Blocks and wires of "branch": "nemo" are grey while the switch is on MO.
const Diagram = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const NARROW = 860; // px
  // Sizes in viewBox units; the style sheet uses the same ones for the SVG text.
  const SIZES = {
    wide: { name: 18, label: 17, note: 16, row: 22, texRow: 27 },
    tall: { name: 15, label: 15, note: 14, row: 19, texRow: 23 },
  };
  const SWITCH = { mo: "MO: without the learned part", nemo: "NeMO: with it" };
  const STATUS = {
    measured: "Measured.",
    estimated: "Estimated from the sensors. It is not the true value.",
    predicted: "Computed with the model. It is not a measurement.",
    observed: "Estimated by the wrench observer. It is not a measurement.",
    commanded: "Commanded: the software sets it.",
    unknown: "Unknown: nothing measures it.",
    optional: "Not connected, neither in the paper nor in this simulator: a possible use.",
    training: "Exists only during training.",
  };
  const LOCK = "M3 7V5a4 4 0 0 1 8 0v2h1v8H2V7zM5 7h4V5a2 2 0 0 0-4 0z";

  function svg(parent, tag, attrs = {}, text) {
    const node = parent.appendChild(document.createElementNS(NS, tag));
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function html(parent, tag, className, text) {
    const node = parent.appendChild(document.createElement(tag));
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function wrap(text, width, size) {
    const max = Math.floor(width / (0.55 * size)), lines = [""];
    for (const word of text.split(" ")) {
      const last = lines[lines.length - 1];
      if (last && (last + " " + word).length > max) lines.push(word);
      else lines[lines.length - 1] = last ? `${last} ${word}` : word;
    }
    return lines;
  }
  const netOf = (w) => w.net || w.id;

  // The path of a wire, with a small hop where it crosses another signal. The hop belongs to the
  // wire that appears later (the horizontal one if both appear together), so that no step shows a
  // hop over nothing.
  function path(wire, view, layout) {
    const points = layout.wires[wire.id].points;
    let d = `M${points[0]}`;
    for (let i = 1; i < points.length; i++) {
      const [x0, y0] = points[i - 1], [x1, y1] = points[i];
      const axis = y0 === y1 ? 0 : 1; // the coordinate that changes
      const from = points[i - 1][axis], to = points[i][axis], level = points[i][1 - axis];
      const hops = new Set();
      for (const other of view.wires) {
        if (netOf(other) === netOf(wire) || other.step > wire.step || (other.step === wire.step && axis === 1)) continue;
        const p = layout.wires[other.id].points;
        for (let j = 1; j < p.length; j++) {
          const at = p[j][axis], a = p[j - 1][1 - axis], b = p[j][1 - axis];
          if (p[j - 1][axis] === at && at > Math.min(from, to) && at < Math.max(from, to) && level > Math.min(a, b) && level < Math.max(a, b)) hops.add(at);
        }
      }
      const dir = Math.sign(to - from);
      for (const at of [...hops].sort((a, b) => dir * (a - b))) {
        const sweep = dir > 0 ? 1 : 0;
        // A dashed wire just breaks: a dashed hop would not read as one.
        const dashed = wire.style !== "signal";
        const before = axis === 0 ? `H${at - 5 * dir}` : `V${at - 5 * dir}`;
        const over = dashed ? `m${axis === 0 ? `${10 * dir} 0` : `0 ${10 * dir}`}` : `a5 5 0 0 ${sweep} ${axis === 0 ? `${10 * dir} 0` : `0 ${10 * dir}`}`;
        d += before + over;
      }
      d += axis === 0 ? `H${x1}` : `V${y1}`;
    }
    return d;
  }
  function arrow(points) {
    const [x0, y0] = points[points.length - 2], [x, y] = points[points.length - 1];
    const dx = Math.sign(x - x0), dy = Math.sign(y - y0);
    return `${x},${y} ${x - 8 * dx - 3.5 * dy},${y - 8 * dy - 3.5 * dx} ${x - 8 * dx + 3.5 * dy},${y - 8 * dy + 3.5 * dx}`;
  }
  const onSegment = ([x, y], [x0, y0], [x1, y1]) => x >= Math.min(x0, x1) && x <= Math.max(x0, x1) && y >= Math.min(y0, y1) && y <= Math.max(y0, y1);

  function create(element, data, math, options = {}) {
    const view = data.views[options.view || Object.keys(data.views)[0]];
    let selected = null, narrow = null, items = new Map();
    let learned = view.blocks.find((b) => b.kind === "switch")?.initial === "nemo";
    element.classList.add("dg");
    element.replaceChildren();
    const stage = html(element, "div", "dg-stage");
    const panel = html(element, "div", "dg-panel");
    panel.setAttribute("aria-live", "polite");

    // Math is the only markup inserted as a string: it was rendered by KaTeX at build time.
    function tex(parent, source, className = "dg-tex") {
      const span = html(parent, "span", className);
      const rendered = math.labels[source];
      if (rendered === undefined) span.textContent = source;
      else span.innerHTML = rendered;
      return span;
    }
    const block = (id) => view.blocks.find((b) => b.id === id);
    const wire = (id) => view.wires.find((w) => w.id === id);
    // Name of a block where it is mentioned away from its drawing.
    const called = (id) => block(id).ref || block(id).name;
    const layoutNow = () => view.layouts[narrow ? "tall" : "wide"];

    function draw() {
      const layout = layoutNow(), size = SIZES[narrow ? "tall" : "wide"];
      const [W, H] = layout.viewBox;
      const focused = element.contains(document.activeElement) ? document.activeElement.dataset.id : null;
      element.classList.toggle("dg-narrow", narrow);
      stage.replaceChildren();
      stage.style.aspectRatio = `${W} / ${H}`;
      items = new Map();
      const root = svg(stage, "svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": `Block diagram: ${view.title}` });
      const overlay = html(stage, "div", "dg-overlay");

      // An HTML label at (x, y) of the viewBox; anchor says which part of the label sits there.
      const place = ([x, y, anchor = "middle"], className, step, id) => {
        const span = html(overlay, "span", `dg-label ${className}`);
        span.style.left = `${(100 * x) / W}%`;
        span.style.top = `${(100 * y) / H}%`;
        span.style.fontSize = `${(100 * size.label) / W}cqw`;
        span.dataset.anchor = anchor;
        span.dataset.step = step;
        span.setAttribute("aria-hidden", "true");
        if (id) {
          // A click on a label is a click on its owner, which also takes the focus (for Escape).
          span.addEventListener("click", () => {
            items.get(id)[0].focus({ preventScroll: true });
            activate(id);
          });
        }
        return span;
      };
      const text = (parent, x, y, anchor, className, content) => svg(parent, "text", { x, y, "text-anchor": anchor, "dominant-baseline": "central", class: className }, content);

      for (const region of view.regions) {
        const [x, y, w, h] = layout.regions[region.id];
        const g = svg(root, "g", { "data-step": region.step });
        if (region.fill) svg(g, "rect", { x, y, width: w, height: h, class: "dg-region" });
        text(g, x + 10, y + 16, "start", "dg-title", region.name);
      }

      const focusable = (item, label, className) => {
        const g = svg(root, "g", { class: className, tabindex: 0, role: "button", "aria-label": label, "data-step": item.step });
        g.dataset.id = item.id;
        g.addEventListener("click", () => activate(item.id));
        g.addEventListener("keydown", (e) => {
          if (e.key !== "Enter" && e.key !== " ") return;
          e.preventDefault();
          e.stopPropagation(); // a talk mode must not take these keys as "next"
          activate(item.id);
        });
        items.set(item.id, [g]);
        return g;
      };

      // Outline of a block according to its kind.
      function shape(g, b, at) {
        if (at.r) {
          svg(g, "circle", { cx: at.cx, cy: at.cy, r: at.r + 5, class: "dg-ring" });
          svg(g, "circle", { cx: at.cx, cy: at.cy, r: at.r, class: "dg-shape" });
          if (b.glyph) text(g, at.cx, at.cy, "middle", "dg-glyph", b.glyph);
          return;
        }
        const { x, y, w, h } = at, down = at.dir === "down";
        svg(g, "rect", { x: x - 4, y: y - 4, width: w + 8, height: h + 8, rx: 5, class: "dg-ring" });
        if (b.kind === "store") {
          const rx = w / 2, ry = 9;
          svg(g, "path", { d: `M${x} ${y + ry}a${rx} ${ry} 0 0 1 ${w} 0v${h - 2 * ry}a${rx} ${ry} 0 0 1 ${-w} 0z`, class: "dg-shape" });
          svg(g, "path", { d: `M${x} ${y + ry}a${rx} ${ry} 0 0 0 ${w} 0`, class: "dg-shape dg-open" });
        } else if (b.kind === "gain") {
          const d = down ? `M${x} ${y}h${w}L${x + w / 2} ${y + h}z` : `M${x} ${y}L${x + w} ${y + h / 2}L${x} ${y + h}z`;
          svg(g, "path", { d, class: "dg-shape" });
        } else if (b.kind === "switch") {
          // Two contacts and a lever, lifted when open.
          const mid = down ? x + w / 2 : y + h / 2, a = down ? y : x, length = down ? h : w;
          const at0 = a + length / 4, at1 = a + (3 * length) / 4, lift = learned ? 0 : length / 3;
          const point = (along, off) => (down ? `${mid + off} ${along}` : `${along} ${mid - off}`);
          svg(g, "rect", { x, y, width: w, height: h, class: "dg-pad" });
          svg(g, "path", { d: `M${point(a, 0)}L${point(at0, 0)}L${point(at1 - (learned ? 0 : 6), lift)}M${point(at1, 0)}L${point(a + length, 0)}`, class: "dg-shape dg-open dg-lever" });
          for (const along of [at0, at1]) {
            const [cx, cy] = point(along, 0).split(" ");
            svg(g, "circle", { cx, cy, r: 2.8, class: "dg-contact" });
          }
        } else {
          svg(g, "rect", { x, y, width: w, height: h, rx: b.kind === "mux" ? 0 : 3, class: `dg-shape${b.kind === "mux" ? " dg-bar" : ""}` });
          if (b.kind === "mux") svg(g, "rect", { x: x - 6, y: y - 6, width: w + 12, height: h + 12, class: "dg-pad" });
        }
      }
      const off = (item) => (item.branch === "nemo" && !learned ? " dg-off" : "");
      const drawBlock = (b) => {
        const at = layout.blocks[b.id];
        const g = focusable(b, `${called(b.id)}. ${b.role}`, `dg-block dg-c-${b.color}${b.dashed ? " dg-dashed" : ""}${off(b)}`);
        shape(g, b, at);
        if (b.kind === "switch") {
          g.setAttribute("role", "switch");
          g.setAttribute("aria-checked", String(learned));
          g.setAttribute("aria-label", `Learned part in the wrench observer. ${SWITCH[learned ? "nemo" : "mo"]}.`);
          for (const [i, [state, words]] of Object.entries(SWITCH).entries()) {
            const node = text(g, at.words[0], at.words[1] + i * size.row, "middle", `dg-note dg-choice${learned === (state === "nemo") ? " dg-on" : ""}`, words);
            node.addEventListener("click", (e) => {
              e.stopPropagation();
              setSwitch(state);
            });
          }
          return;
        }
        if (at.r || b.kind === "mux") return;
        const names = b.bare ? [] : wrap(b.name, at.w - 6, size.name), lines = b.lines || [];
        // A triangle is wide at its base: its symbol sits towards it.
        const cx = at.x + at.w * (b.kind === "gain" && at.dir !== "down" ? 0.38 : 0.5);
        const cy = at.y + at.h * (b.kind === "gain" && at.dir === "down" ? 0.36 : 0.5);
        const rows = lines.map((l) => (l.tex ? size.texRow : size.row)); // a symbol with a mark above needs more room
        // The cylinder has its lid on top: its text sits a little lower.
        let y = cy - (names.length * size.row + rows.reduce((a, b) => a + b, 0)) / 2 + size.row / 2 + (b.kind === "store" ? 7 : 0);
        for (const line of names) {
          text(g, cx, y, "middle", "dg-name", line);
          y += size.row;
        }
        for (const [i, line] of lines.entries()) {
          if (line.tex) tex(place([cx, y + (rows[i] - size.row) / 2 + 1, "middle"], `dg-blocktex dg-c-${b.color}${off(b)}`, b.step, b.id), line.tex);
          else {
            const shift = line.icon ? 7 : 0;
            text(g, cx + shift, y + 1, "middle", "dg-note", line.text);
            const half = 0.25 * size.note * line.text.length;
            if (line.icon === "lock") svg(g, "path", { d: LOCK, class: "dg-lock", "fill-rule": "evenodd", transform: `translate(${cx + shift - half - 17} ${y - 7})` });
          }
          y += rows[i];
        }
      };
      const drawWire = (w) => {
        const at = layout.wires[w.id];
        const words = w.words ? `${w.words.replace(/,$/, "")}. ` : "";
        const g = focusable(w, `Signal from ${called(w.from)} to ${called(w.to)}: ${words}${w.meaning} ${STATUS[w.status]}`, `dg-wire dg-c-${w.color} dg-s-${w.style}${off(w)}`);
        const d = path(w, view, layout);
        svg(g, "path", { d, class: "dg-hit hit" });
        svg(g, "path", { d, class: "dg-line" });
        svg(g, "polygon", { points: arrow(at.points), class: "dg-arrow" });
        if (w.sign) text(g, at.sign[0], at.sign[1], "middle", "dg-sign", w.sign === "-" ? "−" : "+");
        if (!at.label) return;
        // "show": the symbol, the words, both on one line, or the words above the symbol.
        const label = place(at.label, `dg-wirelabel dg-c-${w.color} dg-show-${at.show}${off(w)}`, w.step, w.id);
        if (at.width) { // the words take more than one line
          label.classList.add("dg-wrap");
          label.style.width = `${(100 * at.width) / W}%`;
        }
        if (at.show !== "tex") html(label, "span", "dg-words", w.words);
        if (at.show !== "words") tex(label, (w.label || w).tex);
        items.get(w.id).push(label);
      };
      for (const id of view.order) {
        const b = block(id);
        if (b) drawBlock(b);
        else drawWire(wire(id));
      }
      for (const [x, y] of layout.dots) {
        const through = view.wires.filter((w) => layout.wires[w.id].points.some((p, i, all) => i && onSegment([x, y], all[i - 1], p)));
        // A dot is there once two of its branches are.
        const step = through.map((w) => w.step).sort((a, b) => a - b)[1];
        svg(root, "circle", { cx: x, cy: y, r: 2.8, class: `dg-dot dg-c-${through[0].color}${off(through[0])}`, "data-step": step });
      }
      if (focused && items.has(focused)) items.get(focused)[0].focus({ preventScroll: true });
      show();
      fit();
      element.dispatchEvent(new CustomEvent("diagramdrawn"));
    }

    // In a host with a height of its own the drawing takes the largest size that fits in it.
    function fit() {
      const [W, H] = layoutNow().viewBox;
      // With its children out of the way, a host of automatic height collapses.
      stage.style.display = panel.style.display = "none";
      const style = getComputedStyle(element);
      const width = element.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
      const height = element.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
      stage.style.display = panel.style.display = "";
      const fixed = height > 1;
      element.classList.toggle("dg-fixed", fixed);
      stage.style.width = fixed ? `${Math.min(width, (height * W) / H, narrow ? 440 : Infinity)}px` : "";
    }

    function chip(parent, wireData, other) {
      const li = html(parent, "li");
      const button = html(li, "button", "dg-chip");
      button.type = "button";
      tex(button, wireData.tex);
      html(button, "span", "", ` ${other}`);
      button.addEventListener("click", () => {
        select(wireData.id);
        items.get(wireData.id)[0].focus({ preventScroll: true });
      });
    }

    // The panel is there only while something is selected.
    function show() {
      for (const [id, nodes] of items) {
        for (const node of nodes) node.classList.toggle("dg-selected", id === selected);
        if (nodes[0].getAttribute("role") === "button") nodes[0].setAttribute("aria-pressed", String(id === selected));
      }
      panel.replaceChildren();
      panel.hidden = !selected;
      if (!selected) return;
      const b = block(selected), w = wire(selected);
      if (b) {
        html(panel, "h3", "", called(b.id));
        html(panel, "p", "", b.role + (b.locked ? " Its parameters are locked: not trained." : ""));
        if (b.tex) tex(panel, b.tex, "dg-equation");
        const lists = html(panel, "div", "dg-io");
        for (const [title, end, far, word] of [["Inputs", "to", "from", "from"], ["Outputs", "from", "to", "to"]]) {
          const box = html(lists, "div");
          html(box, "h4", "", title);
          const ul = html(box, "ul");
          for (const wireData of view.wires.filter((x) => x[end] === b.id)) chip(ul, wireData, `${word} ${called(wireData[far])}`);
          if (!ul.children.length) html(ul, "li", "dg-hint", "none");
        }
        // Sections that are not in the page get no link.
        if (document.getElementById(b.section)) {
          const link = html(html(panel, "p"), "a", "", "Go to the section that explains it");
          link.href = `#${b.section}`;
        }
        return;
      }
      tex(panel, w.tex, "dg-equation");
      const list = html(panel, "dl");
      for (const [term, value] of [
        ["Meaning", w.meaning],
        ["Unit", w.unit],
        ["Status", STATUS[w.status]],
        ["Path", `${called(w.from)} → ${called(w.to)}`],
      ]) {
        html(list, "dt", "", term);
        html(list, "dd", "", value);
      }
    }

    function select(id) {
      selected = id && items.has(id) ? id : null;
      show();
    }
    function setSwitch(state) {
      const next = state === "nemo";
      if (!(state in SWITCH) || next === learned || !view.blocks.some((b) => b.kind === "switch")) return;
      learned = next;
      draw();
      element.dispatchEvent(new CustomEvent("diagramswitch", { detail: state }));
    }
    // Click, Enter or Space: the switch switches, anything else opens its panel.
    function activate(id) {
      if (block(id)?.kind === "switch") setSwitch(learned ? "mo" : "nemo");
      else select(id);
    }
    function resize() {
      if (!element.clientWidth) return; // hidden: keep the drawing it has
      const now = element.clientWidth < NARROW;
      if (now === narrow) return fit();
      narrow = now;
      draw();
    }
    const escape = (e) => {
      if (e.key !== "Escape" || !selected) return;
      e.stopPropagation(); // the first Escape closes the panel, not a talk mode
      select(null);
    };
    element.addEventListener("keydown", escape);
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    resize();
    if (narrow === null) {
      narrow = false;
      draw();
    }

    return {
      select,
      setSwitch,
      destroy() {
        observer.disconnect();
        element.removeEventListener("keydown", escape);
        element.replaceChildren();
        element.classList.remove("dg", "dg-narrow", "dg-fixed");
      },
    };
  }

  return { create };
})();
if (typeof module !== "undefined") module.exports = Diagram;
