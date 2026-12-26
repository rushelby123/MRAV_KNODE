// Block diagrams of the page, drawn from diagram.json: inline SVG for blocks and wires, HTML spans
// for the labels with math (math.json, rendered at build time). Geometry comes from the layouts of
// each view: "wide", or "tall" when the wide one would shrink its text under 13 px.
//
//   Diagram.create(element, data, math, {view: "training"}) -> {setView, select, destroy}
//
// Block kinds: block, integrator, store (cylinder), mux (bar), sum (circle), gain (triangle,
// pointing right) and switch ("on": true or false). A block is drawn with its name and its "lines"
// ({text, icon} or {tex}); "tex" is the equation shown in the panel.
const Diagram = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const STATUS = {
    measured: "Measured.",
    estimated: "Estimated from the sensors. It is not the true value.",
    predicted: "Predicted by the model. It is not a measurement.",
    commanded: "Commanded.",
    unknown: "Unknown: nothing measures it.",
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
    const max = Math.floor(width / (0.56 * size)), lines = [""];
    for (const word of text.split(" ")) {
      const last = lines[lines.length - 1];
      if (last && (last + " " + word).length > max) lines.push(word);
      else lines[lines.length - 1] = last ? `${last} ${word}` : word;
    }
    return lines;
  }
  const netOf = (w) => w.net || w.id;

  // The path of a wire, with a small hop where a horizontal segment crosses another signal.
  function path(wire, view, layout) {
    const points = layout.wires[wire.id].points;
    let d = `M${points[0]}`;
    for (let i = 1; i < points.length; i++) {
      const [x0, y0] = points[i - 1], [x1, y1] = points[i];
      if (y0 === y1) {
        const hops = new Set();
        for (const other of view.wires) {
          if (netOf(other) === netOf(wire)) continue;
          const p = layout.wires[other.id].points;
          for (let j = 1; j < p.length; j++) {
            const [x, a] = p[j - 1], [x2, b] = p[j];
            if (x === x2 && x > Math.min(x0, x1) && x < Math.max(x0, x1) && y0 > Math.min(a, b) && y0 < Math.max(a, b)) hops.add(x);
          }
        }
        const dir = Math.sign(x1 - x0);
        for (const x of [...hops].sort((a, b) => dir * (a - b))) d += `H${x - 5 * dir}a5 5 0 0 ${dir > 0 ? 1 : 0} ${10 * dir} 0`;
        d += `H${x1}`;
      } else d += `V${y1}`;
    }
    return d;
  }
  function arrow(points) {
    const [x0, y0] = points[points.length - 2], [x, y] = points[points.length - 1];
    const dx = Math.sign(x - x0), dy = Math.sign(y - y0);
    return `${x},${y} ${x - 8 * dx - 3.5 * dy},${y - 8 * dy - 3.5 * dx} ${x - 8 * dx + 3.5 * dy},${y - 8 * dy + 3.5 * dx}`;
  }

  function create(element, data, math, options = {}) {
    let name = options.view || Object.keys(data.views)[0];
    let selected = null, narrow = null, items = new Map();
    element.classList.add("dg");
    element.replaceChildren();
    const message = html(element, "p", "dg-message");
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
    const view = () => data.views[name];
    const block = (id) => view().blocks.find((b) => b.id === id);
    const wire = (id) => view().wires.find((w) => w.id === id);

    // Name of a block where it is mentioned away from its drawing.
    const called = (id) => block(id).ref || block(id).name;

    function draw() {
      const v = view(), layout = v.layouts[narrow ? "tall" : "wide"];
      const [W, H] = layout.viewBox;
      const focused = element.contains(document.activeElement) ? document.activeElement.dataset.id : null;
      element.classList.toggle("dg-narrow", narrow);
      message.replaceChildren();
      const marks = ["dg-real", "dg-learned", "dg-residual"];
      v.message.forEach((part, i) => html(message, "span", i % 2 ? "" : marks[i / 2], part));
      stage.replaceChildren();
      items = new Map();
      const root = svg(stage, "svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": `Block diagram: ${v.title}` });
      const overlay = html(stage, "div", "dg-overlay");

      // An HTML label at (x, y) of the viewBox; anchor says which part of the label sits there.
      const place = ([x, y, anchor = "middle"], className, id) => {
        const span = html(overlay, "span", `dg-label ${className}`);
        span.style.left = `${(100 * x) / W}%`;
        span.style.top = `${(100 * y) / H}%`;
        span.style.fontSize = `${(100 * 15) / W}cqw`;
        span.dataset.anchor = anchor;
        span.setAttribute("aria-hidden", "true");
        if (id) span.addEventListener("click", () => select(id));
        return span;
      };
      const text = (parent, x, y, anchor, className, content) => svg(parent, "text", { x, y, "text-anchor": anchor, "dominant-baseline": "central", class: className }, content);

      for (const region of v.regions) {
        const [x, y, w, h] = layout.regions[region.id];
        if (region.fill) svg(root, "rect", { x, y, width: w, height: h, class: "dg-region" });
        text(root, x + 10, y + 14, "start", "dg-title", region.name);
      }

      const focusable = (id, label, className) => {
        const g = svg(root, "g", { class: className, tabindex: 0, role: "button", "aria-label": label, "aria-pressed": "false" });
        g.dataset.id = id;
        g.addEventListener("click", () => select(id));
        g.addEventListener("keydown", (e) => {
          if (e.key !== "Enter" && e.key !== " ") return;
          e.preventDefault();
          select(id);
        });
        items.set(id, [g]);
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
        const { x, y, w, h } = at;
        svg(g, "rect", { x: x - 4, y: y - 4, width: w + 8, height: h + 8, rx: 5, class: "dg-ring" });
        if (b.kind === "store") {
          const rx = w / 2, ry = 8;
          svg(g, "path", { d: `M${x} ${y + ry}a${rx} ${ry} 0 0 1 ${w} 0v${h - 2 * ry}a${rx} ${ry} 0 0 1 ${-w} 0z`, class: "dg-shape" });
          svg(g, "path", { d: `M${x} ${y + ry}a${rx} ${ry} 0 0 0 ${w} 0`, class: "dg-shape dg-open" });
        } else if (b.kind === "gain") {
          svg(g, "path", { d: `M${x} ${y}L${x + w} ${y + h / 2}L${x} ${y + h}z`, class: "dg-shape" });
        } else if (b.kind === "switch") {
          const end = b.on ? y + h / 2 : y;
          svg(g, "path", { d: `M${x} ${y + h / 2}h${w / 4}L${x + (3 * w) / 4} ${end}M${x + (3 * w) / 4} ${y + h / 2}h${w / 4}`, class: "dg-shape dg-open" });
        } else {
          svg(g, "rect", { x, y, width: w, height: h, rx: b.kind === "mux" ? 0 : 3, class: `dg-shape${b.kind === "mux" ? " dg-bar" : ""}` });
          if (b.kind === "mux") svg(g, "rect", { x: x - 6, y: y - 6, width: w + 12, height: h + 12, class: "dg-pad" });
        }
      }
      const drawBlock = (b) => {
        const at = layout.blocks[b.id];
        const g = focusable(b.id, `${called(b.id)}. ${b.role}`, `dg-block dg-c-${b.color}${b.dashed ? " dg-dashed" : ""}`);
        shape(g, b, at);
        if (at.r || b.kind === "mux") return;
        const names = wrap(b.name, at.w - 6, 15), lines = b.lines || [];
        const cx = at.x + at.w / 2;
        // The cylinder has its lid on top: its text sits a little lower.
        const tall = lines.map((l) => (l.tex ? 23 : 19)); // a symbol with a mark above needs more room
        let y = at.y + (at.h - names.length * 18 - tall.reduce((a, b) => a + b, 0)) / 2 + 9 + (b.kind === "store" ? 6 : 0);
        for (const line of names) {
          text(g, cx, y, "middle", "dg-name", line);
          y += 18;
        }
        for (const [i, line] of lines.entries()) {
          if (line.tex) tex(place([cx, y + 4], `dg-blocktex dg-c-${b.color}`, b.id), line.tex);
          else {
            const shift = line.icon ? 7 : 0;
            const node = text(g, cx + shift, y + 1, "middle", "dg-note", line.text);
            if (line.icon === "lock") svg(g, "path", { d: LOCK, class: "dg-lock", "fill-rule": "evenodd", transform: `translate(${cx + shift - node.getComputedTextLength() / 2 - 16} ${y - 6})` });
          }
          y += tall[i];
        }
      };
      const drawWire = (w) => {
        const at = layout.wires[w.id];
        const words = w.words ? `${w.words.replace(/,$/, "")}. ` : "";
        const g = focusable(w.id, `Signal from ${called(w.from)} to ${called(w.to)}: ${words}${w.meaning} ${STATUS[w.status]}`, `dg-wire dg-c-${w.color} dg-s-${w.style}`);
        const d = path(w, v, layout);
        svg(g, "path", { d, class: "dg-hit" });
        svg(g, "path", { d, class: "dg-line" });
        svg(g, "polygon", { points: arrow(at.points), class: "dg-arrow" });
        if (w.sign) text(g, at.sign[0], at.sign[1], "middle", "dg-sign", w.sign === "-" ? "−" : "+");
        if (!at.label) return;
        // "show": the symbol, the words, both on one line, or the words above the symbol.
        const label = place(at.label, `dg-wirelabel dg-c-${w.color} dg-show-${at.show}`, w.id);
        if (at.show !== "tex") html(label, "span", "dg-words", w.words);
        if (at.show !== "words") tex(label, (w.label || w).tex);
        items.get(w.id).push(label);
      };
      for (const id of v.order) {
        const b = block(id);
        if (b) drawBlock(b);
        else drawWire(wire(id));
      }
      for (const [x, y] of layout.dots) {
        const owner = v.wires.find((w) => layout.wires[w.id].points.some((p, i, all) => i && onSegment([x, y], all[i - 1], p)));
        svg(root, "circle", { cx: x, cy: y, r: 2.8, class: `dg-dot dg-c-${owner.color}` });
      }
      if (focused && items.has(focused)) items.get(focused)[0].focus({ preventScroll: true });
      show();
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

    function show() {
      for (const [id, nodes] of items) {
        for (const node of nodes) node.classList.toggle("dg-selected", id === selected);
        nodes[0].setAttribute("aria-pressed", String(id === selected));
      }
      panel.replaceChildren();
      panel.classList.toggle("dg-empty", !selected);
      if (!selected) {
        html(panel, "p", "dg-hint", "Select a block or a wire for details.");
        return;
      }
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
          for (const wireData of view().wires.filter((x) => x[end] === b.id)) chip(ul, wireData, `${word} ${called(wireData[far])}`);
          if (!ul.children.length) html(ul, "li", "dg-hint", "none");
        }
        // Sections still to be written get no link.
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
    function setView(next) {
      if (!data.views[next]) return false;
      name = next;
      selected = null;
      draw();
      return true;
    }
    function resize() {
      // 14 units is the smallest text of a layout.
      const now = element.clientWidth < (view().layouts.wide.viewBox[0] * 13) / 14;
      if (now === narrow) return;
      narrow = now;
      draw();
    }
    const escape = (e) => {
      if (e.key === "Escape" && selected) select(null);
    };
    element.addEventListener("keydown", escape);
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    resize();

    return {
      setView,
      select,
      destroy() {
        observer.disconnect();
        element.removeEventListener("keydown", escape);
        element.replaceChildren();
        element.classList.remove("dg", "dg-narrow");
      },
    };
  }

  const onSegment = ([x, y], [x0, y0], [x1, y1]) => x >= Math.min(x0, x1) && x <= Math.max(x0, x1) && y >= Math.min(y0, y1) && y <= Math.max(y0, y1);

  return { create };
})();
if (typeof module !== "undefined") module.exports = Diagram;
