// Block diagrams of the page, drawn from diagram.json: inline SVG for blocks and wires, HTML spans
// for the math (math.json, rendered at build time). Geometry comes from the layouts of each view,
// "wide" or "tall" according to the width of the container.
//
//   Diagram.create(element, data, math, {view: "training"}) -> {setView, select, destroy}
const Diagram = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const NARROW = 860; // px: below it the 14-unit text of the wide layout would drop under 12 px
  const STATUS = {
    measured: "Measured on the real drone.",
    commanded: "Commanded: the thrusts asked from the rotors, stored in the logs.",
    estimated: "Predicted by the model. It is not a measurement.",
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
        for (const x of [...hops].sort((a, b) => dir * (a - b))) d += `H${x - 6 * dir}a6 6 0 0 ${dir > 0 ? 1 : 0} ${12 * dir} 0`;
        d += `H${x1}`;
      } else d += `V${y1}`;
    }
    return d;
  }
  function arrow(points) {
    const [x0, y0] = points[points.length - 2], [x, y] = points[points.length - 1];
    const dx = Math.sign(x - x0), dy = Math.sign(y - y0);
    return `${x},${y} ${x - 9 * dx - 4.5 * dy},${y - 9 * dy - 4.5 * dx} ${x - 9 * dx + 4.5 * dy},${y - 9 * dy + 4.5 * dx}`;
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

      // A label at (x, y) of the viewBox; anchor says which part of the label sits there.
      const place = (source, [x, y, anchor = "middle"], className, id, size = 15) => {
        const span = tex(overlay, source, `dg-label ${className}`);
        span.style.left = `${(100 * x) / W}%`;
        span.style.top = `${(100 * y) / H}%`;
        span.style.fontSize = `${(100 * size) / W}cqw`;
        span.dataset.anchor = anchor;
        span.setAttribute("aria-hidden", "true");
        if (id) span.addEventListener("click", () => select(id));
        return span;
      };
      const text = (parent, x, y, anchor, className, content) => svg(parent, "text", { x, y, "text-anchor": anchor, "dominant-baseline": "central", class: className }, content);

      for (const region of v.regions) {
        const [x, y, w, h] = layout.regions[region.id];
        svg(root, "rect", { x, y, width: w, height: h, rx: 10, class: `dg-region dg-region-${region.id}` });
        text(root, x + 10, y + 15, "start", "dg-title", region.name);
      }
      for (const frame of v.frames) {
        const [x, y, w, h] = layout.frames[frame.id];
        svg(root, "rect", { x, y, width: w, height: h, rx: 8, class: "dg-frame" });
        const title = text(root, x + 8, y + 13, "start", "dg-title", frame.name);
        place(frame.tex, [x + 14 + title.getComputedTextLength(), y + 12, "start"], "dg-ink");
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
      const drawBlock = (b) => {
        const at = layout.blocks[b.id];
        const g = focusable(b.id, `${b.name}. ${b.role}`, `dg-block dg-c-${b.color}`);
        if (at.r) {
          svg(g, "circle", { cx: at.cx, cy: at.cy, r: at.r + 6, class: "dg-hit" });
          svg(g, "circle", { cx: at.cx, cy: at.cy, r: at.r, class: "dg-shape" });
          if (at.caption) text(g, at.caption[0], at.caption[1], at.caption[2], "dg-name", b.name);
          return;
        }
        svg(g, "rect", { x: at.x, y: at.y, width: at.w, height: at.h, rx: 6, class: "dg-shape" });
        const lines = wrap(b.name, at.w - 8, 15);
        const height = lines.length * 18 + 26 + (b.note ? 20 : 0);
        const cx = at.x + at.w / 2;
        let y = at.y + (at.h - height) / 2 + 9;
        for (const line of lines) {
          text(g, cx, y, "middle", "dg-name", line);
          y += 18;
        }
        place(b.tex, [cx, y + 5], "dg-ink", b.id);
        y += 30;
        if (b.note) {
          const width = b.note.length * 7;
          if (b.locked) svg(g, "path", { d: LOCK, class: "dg-lock", "fill-rule": "evenodd", transform: `translate(${cx - width / 2 - 14} ${y - 9})` });
          text(g, cx + (b.locked ? 6 : 0), y, "middle", "dg-note", b.note);
        }
      };
      const drawWire = (w) => {
        const at = layout.wires[w.id];
        const from = block(w.from).name, to = block(w.to).name;
        const g = focusable(w.id, `Signal from ${from} to ${to}: ${w.meaning} ${STATUS[w.status]}`, `dg-wire dg-c-${w.color} dg-s-${w.style}`);
        const d = path(w, v, layout);
        svg(g, "path", { d, class: "dg-hit" });
        svg(g, "path", { d, class: "dg-line" });
        svg(g, "polygon", { points: arrow(at.points), class: "dg-arrow" });
        if (w.sign) text(g, at.sign[0], at.sign[1], "middle", "dg-sign", w.sign === "-" ? "−" : "+");
        if (w.tag) text(g, at.tag[0], at.tag[1], at.tag[2], "dg-tag", w.tag);
        items.get(w.id).push(place(w.tex, at.label, "dg-wirelabel", w.id));
      };
      for (const id of v.order) {
        const b = block(id);
        if (b) drawBlock(b);
        else drawWire(wire(id));
      }
      for (const [x, y] of layout.dots) {
        const owner = v.wires.find((w) => layout.wires[w.id].points.some((p, i, all) => i && onSegment([x, y], all[i - 1], p)));
        svg(root, "circle", { cx: x, cy: y, r: 4, class: `dg-dot dg-c-${owner.color}` });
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
      if (!selected) {
        html(panel, "p", "dg-hint", "Select a block or a wire to see what it is: click or tap it, or move to it with Tab and press Enter. Escape clears.");
        return;
      }
      const b = block(selected), w = wire(selected);
      if (b) {
        html(panel, "h3", "", b.name);
        html(panel, "p", "", b.role + (b.locked ? " Its parameters are locked: not trained." : ""));
        if (b.tex) tex(panel, b.tex, "dg-equation");
        const lists = html(panel, "div", "dg-io");
        for (const [title, end, far, word] of [["Inputs", "to", "from", "from"], ["Outputs", "from", "to", "to"]]) {
          const box = html(lists, "div");
          html(box, "h4", "", title);
          const ul = html(box, "ul");
          for (const wireData of view().wires.filter((x) => x[end] === b.id)) chip(ul, wireData, `${word} ${block(wireData[far]).name}`);
          if (!ul.children.length) html(ul, "li", "dg-hint", "none");
        }
        // The section may not be written yet.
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
        ["Path", `${block(w.from).name} → ${block(w.to).name}`],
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
      const now = element.clientWidth < NARROW;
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
