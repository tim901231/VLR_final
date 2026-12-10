// Interactive charts for the project page. No dependencies: plain SVG drawn from window.LHC_DATA
// (assets/data/charts.js, written by scope2/analysis/make_web_data.py). Each chart has a hover/focus tooltip and a
// "Show the numbers" table, so no value depends on hovering or on colour alone.
(function () {
  "use strict";
  var D = window.LHC_DATA;
  if (!D) return;
  var NS = "http://www.w3.org/2000/svg";
  var C = {
    s1: "#257de0", s2: "#f47230", s3: "#00b894",
    ink: "#1f2328", ink2: "#5a6270", grid: "#e6e8eb", axis: "#c3c8cf", ref: "#8a919b", surface: "#ffffff"
  };

  // ---------- small helpers ----------
  function el(tag, attrs, parent) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function txt(parent, x, y, s, attrs) {
    var t = el("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  function scale(d0, d1, r0, r1) {
    return function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); };
  }
  function fmt(v) { return Math.round(v).toLocaleString("en-US"); }
  function svgRoot(box, w, h, label) {
    var s = el("svg", { viewBox: "0 0 " + w + " " + h, width: w, height: h, role: "img", "aria-label": label });
    s.classList.add("viz-svg");
    box.appendChild(s);
    return s;
  }
  // tooltip: rows of {color, value, label}; values lead, names follow (all via textContent)
  function makeTip(box) {
    var tip = document.createElement("div");
    tip.className = "viz-tip";
    tip.hidden = true;
    box.appendChild(tip);
    return {
      show: function (x, y, title, rows) {
        tip.textContent = "";
        if (title) {
          var h = document.createElement("div");
          h.className = "viz-tip-title";
          h.textContent = title;
          tip.appendChild(h);
        }
        rows.forEach(function (r) {
          var row = document.createElement("div");
          row.className = "viz-tip-row";
          if (r.color) {
            var k = document.createElement("span");
            k.className = r.box ? "viz-key-box" : "viz-key-line";
            k.style.background = r.color;
            row.appendChild(k);
          }
          var v = document.createElement("b");
          v.textContent = r.value;
          row.appendChild(v);
          var l = document.createElement("span");
          l.className = "viz-tip-label";
          l.textContent = r.label;
          row.appendChild(l);
          tip.appendChild(row);
        });
        tip.hidden = false;
        var bw = box.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
        var left = x + 14 + tw > bw ? x - 14 - tw : x + 14;
        tip.style.left = Math.max(0, left) + "px";
        tip.style.top = Math.max(0, y - th / 2) + "px";
      },
      hide: function () { tip.hidden = true; }
    };
  }
  function legend(box, items) {
    var lg = document.createElement("div");
    lg.className = "viz-legend";
    items.forEach(function (it) {
      var s = document.createElement("span");
      var k = document.createElement("span");
      k.className = it.shape === "line" ? "viz-key-line" : it.shape === "dot" ? "viz-key-dot" : "viz-key-box";
      k.style.background = it.color;
      s.appendChild(k);
      s.appendChild(document.createTextNode(it.label));
      lg.appendChild(s);
    });
    box.appendChild(lg);
  }
  function table(box, head, rows) {
    var det = document.createElement("details");
    det.className = "viz-table";
    var sum = document.createElement("summary");
    sum.textContent = "Show the numbers";
    det.appendChild(sum);
    var t = document.createElement("table");
    var tr = document.createElement("tr");
    head.forEach(function (h) { var th = document.createElement("th"); th.textContent = h; tr.appendChild(th); });
    t.appendChild(tr);
    rows.forEach(function (r) {
      var row = document.createElement("tr");
      r.forEach(function (c) { var td = document.createElement("td"); td.textContent = c; row.appendChild(td); });
      t.appendChild(row);
    });
    det.appendChild(t);
    box.appendChild(det);
  }
  function hgrid(svg, x0, x1, y, label, anchorRight) {
    el("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: C.grid, "stroke-width": 1 }, svg);
    if (label !== undefined)
      txt(svg, x0 - 8, y + 4, label, { class: "viz-tick", "text-anchor": "end" });
  }
  function vgrid(svg, x, y0, y1, label) {
    el("line", { x1: x, x2: x, y1: y0, y2: y1, stroke: C.grid, "stroke-width": 1 }, svg);
    if (label !== undefined) txt(svg, x, y1 + 18, label, { class: "viz-tick", "text-anchor": "middle" });
  }
  // row label at the left of a plot; on narrow screens long labels wrap onto lines of at most maxChars
  function rowLabel(svg, x, cy, label, maxChars) {
    var lines = [label];
    if (maxChars && label.length > maxChars) {
      lines = [];
      var cur = "";
      label.split(" ").forEach(function (w) {
        if (cur && (cur + " " + w).length > maxChars) { lines.push(cur); cur = w; }
        else cur = cur ? cur + " " + w : w;
      });
      if (cur) lines.push(cur);
    }
    var lh = 15, y0 = cy + 4 - (lines.length - 1) * lh / 2;
    lines.forEach(function (ln, i) { txt(svg, x, y0 + i * lh, ln, { class: "viz-label", "text-anchor": "end" }); });
  }
  // draw a chart now and again whenever its box changes width
  function responsive(box, draw) {
    var plot = document.createElement("div");
    plot.className = "viz-plot";
    box.appendChild(plot);
    var last = 0;
    function go() {
      var w = Math.round(plot.clientWidth);
      if (!w || w === last) return;
      last = w;
      plot.textContent = "";
      draw(plot, w);
    }
    go();
    if (window.ResizeObserver) new ResizeObserver(go).observe(plot);
    else window.addEventListener("resize", go);
  }

  // ---------- chart 1: score during training ----------
  function curvesChart(box) {
    var series = D.curves, colors = { state: C.s1, px224: C.s2, px64: C.s3 };
    legend(box, series.map(function (s) { return { label: s.label, color: colors[s.key], shape: "line" }; }));
    responsive(box, function (plot, W) {
      var narrow = W < 560, H = narrow ? 280 : 330;
      var m = { l: 48, r: narrow ? 70 : 84, t: 14, b: 44 };
      var svg = svgRoot(plot, W, H, "Training score of three kinds of policy over PPO steps");
      var x = scale(0, 3, m.l, W - m.r), y = scale(-100, 800, H - m.b, m.t);
      [0, 200, 400, 600, 800].forEach(function (v) { hgrid(svg, m.l, W - m.r, y(v), fmt(v)); });
      [0, 1, 2, 3].forEach(function (v) { vgrid(svg, x(v), m.t, H - m.b, String(v)); });
      txt(svg, (m.l + W - m.r) / 2, H - 6, "PPO steps (millions)", { class: "viz-axis-title", "text-anchor": "middle" });
      // reference levels: scripted cooks on the same 20 test games
      [["best rule", D.ref.best_rule], ["teacher", D.ref.teacher]].forEach(function (r) {
        el("line", { x1: m.l, x2: W - m.r, y1: y(r[1]), y2: y(r[1]), stroke: C.ref, "stroke-width": 1 }, svg);
        txt(svg, m.l + 6, y(r[1]) - 6, r[0] + " (" + fmt(r[1]) + ")", { class: "viz-ref" });
      });
      series.forEach(function (s) {
        var c = colors[s.key], p = s.points;
        var band = p.map(function (q) { return x(q[0]) + "," + y(q[3]); }).join(" ") + " " +
          p.slice().reverse().map(function (q) { return x(q[0]) + "," + y(q[2]); }).join(" ");
        el("polygon", { points: band, fill: c, "fill-opacity": 0.12, stroke: "none" }, svg);
      });
      series.forEach(function (s) {
        var c = colors[s.key], p = s.points;
        el("polyline", { points: p.map(function (q) { return x(q[0]) + "," + y(q[1]); }).join(" "), fill: "none",
          stroke: c, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        var e = p[p.length - 1];
        el("circle", { cx: x(e[0]), cy: y(e[1]), r: 4, fill: c, stroke: C.surface, "stroke-width": 2 }, svg);
        // end label: 224 px sits just under the best-rule line, so it goes below its end dot
        var below = s.key === "px224";
        txt(svg, x(e[0]) + 8, y(e[1]) + (below ? 18 : 4), s.label, { class: "viz-label" });
      });
      // crosshair + one tooltip listing every series at that step
      var tip = makeTip(plot);
      var hair = el("line", { y1: m.t, y2: H - m.b, stroke: C.ink2, "stroke-width": 1, visibility: "hidden" }, svg);
      var hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
      function at(px) {
        var step = (px - m.l) / (W - m.l - m.r) * 3, best = null;
        series[0].points.forEach(function (q) { if (!best || Math.abs(q[0] - step) < Math.abs(best - step)) best = q[0]; });
        return best;
      }
      function move(ev) {
        var r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
        var step = at(px), rows = [];
        series.forEach(function (s) {
          var q = s.points.filter(function (q) { return Math.abs(q[0] - step) < 1e-6; })[0];
          if (q) rows.push({ color: colors[s.key], value: fmt(q[1]), label: s.label + " (seeds " + fmt(q[2]) + " to " + fmt(q[3]) + ")" });
          else rows.push({ color: colors[s.key], value: "–", label: s.label + " (trained for 1.5M steps)" });
        });
        hair.setAttribute("x1", x(step)); hair.setAttribute("x2", x(step)); hair.setAttribute("visibility", "visible");
        tip.show(x(step) * r.width / W, (ev.clientY - r.top), step.toFixed(2) + "M PPO steps", rows);
      }
      hit.addEventListener("pointermove", move);
      hit.addEventListener("pointerleave", function () { tip.hide(); hair.setAttribute("visibility", "hidden"); });
    });
    var rows = [];
    series.forEach(function (s) {
      var p = s.points, picks = [0, Math.floor(p.length / 2), p.length - 1];
      picks.forEach(function (i) { rows.push([s.label, p[i][0].toFixed(2) + "M", fmt(p[i][1]), fmt(p[i][2]) + " to " + fmt(p[i][3])]); });
    });
    table(box, ["policy", "PPO steps", "mean score", "seeds"], rows);
  }

  // ---------- chart 2: final score of every seed ----------
  function seedsChart(box) {
    var groups = D.seeds;
    legend(box, [{ label: "cooks both soups", color: C.s1, shape: "dot" }, { label: "tomato soup only", color: C.s2, shape: "dot" }]);
    responsive(box, function (plot, W) {
      var narrow = W < 560, rowH = narrow ? 52 : 46;
      var m = { l: narrow ? 130 : 196, r: 20, t: 24, b: 44 };
      var H = m.t + m.b + rowH * groups.length;
      var svg = svgRoot(plot, W, H, "Final score of every trained seed");
      var x = scale(350, 780, m.l, W - m.r);
      [400, 500, 600, 700].forEach(function (v) { vgrid(svg, x(v), m.t, H - m.b, fmt(v)); });
      txt(svg, (m.l + W - m.r) / 2, H - 6, "score (mean of 20 test games)", { class: "viz-axis-title", "text-anchor": "middle" });
      [["teacher", D.ref.teacher], ["best rule", D.ref.best_rule]].forEach(function (r) {
        el("line", { x1: x(r[1]), x2: x(r[1]), y1: m.t - 4, y2: H - m.b, stroke: C.ref, "stroke-width": 1 }, svg);
        txt(svg, x(r[1]), m.t - 10, r[0], { class: "viz-ref", "text-anchor": "middle" });
      });
      var tip = makeTip(plot);
      groups.forEach(function (g, gi) {
        var cy = m.t + rowH * gi + rowH / 2;
        el("line", { x1: m.l, x2: W - m.r, y1: m.t + rowH * (gi + 1), y2: m.t + rowH * (gi + 1), stroke: C.grid, "stroke-width": 1 }, svg);
        rowLabel(svg, m.l - 10, cy, g.label, narrow ? 16 : 0);
        var n = g.dots.length;
        g.dots.forEach(function (d, i) {
          var dy = n > 1 ? (i / (n - 1) - 0.5) * 22 : 0, c = d.both ? C.s1 : C.s2;
          var grp = el("g", { tabindex: 0, class: "viz-mark", "aria-label": g.label + ", seed " + d.seed + ": " + fmt(d.score) }, svg);
          el("circle", { cx: x(d.score), cy: cy + dy, r: 12, fill: "transparent" }, grp);
          el("circle", { cx: x(d.score), cy: cy + dy, r: 6, fill: c, stroke: C.surface, "stroke-width": 2, class: "viz-dot" }, grp);
          function show() {
            var r = svg.getBoundingClientRect();
            tip.show(x(d.score) * r.width / W, (cy + dy) * r.height / H, g.label + ", seed " + d.seed, [
              { color: c, value: fmt(d.score), label: "score" },
              { value: d.tomato.toFixed(1), label: "tomato soups a game" },
              { value: d.onion.toFixed(1), label: "onion soups a game" }]);
          }
          grp.addEventListener("pointerenter", show);
          grp.addEventListener("focus", show);
          grp.addEventListener("pointerleave", tip.hide);
          grp.addEventListener("blur", tip.hide);
        });
      });
    });
    var rows = [];
    groups.forEach(function (g) {
      g.dots.forEach(function (d) { rows.push([g.label, String(d.seed), fmt(d.score), d.tomato.toFixed(1), d.onion.toFixed(1)]); });
    });
    rows.push(["teacher (scripted)", "–", fmt(D.ref.teacher), "", ""], ["best rule (scripted)", "–", fmt(D.ref.best_rule), "", ""]);
    table(box, ["policy", "seed", "score", "tomato soups", "onion soups"], rows);
  }

  // ---------- chart 3: the jam test ----------
  function jamChart(box) {
    var rowsD = D.jam;
    var measures = [
      { key: "filled", label: "pot with its usual ingredient: filled", color: C.s1 },
      { key: "spoiled", label: "pot with the other ingredient: spoiled", color: C.s2 },
      { key: "taken", label: "finished soup: taken out", color: C.s3 }];
    legend(box, measures.map(function (q) { return { label: q.label, color: q.color, shape: "box" }; }));
    responsive(box, function (plot, W) {
      var narrow = W < 560, bar = 10, gap = 2, rowH = 3 * bar + 2 * gap + 16;
      var m = { l: narrow ? 130 : 236, r: 46, t: 8, b: 44 };
      var H = m.t + m.b + rowH * rowsD.length;
      var svg = svgRoot(plot, W, H, "Jam test: share of cases solved by each kind of training");
      var x = scale(0, 100, m.l, W - m.r);
      [0, 25, 50, 75, 100].forEach(function (v) { vgrid(svg, x(v), m.t, H - m.b, v + "%"); });
      txt(svg, (m.l + W - m.r) / 2, H - 6, "share of 40 cases (mean over seeds)", { class: "viz-axis-title", "text-anchor": "middle" });
      var tip = makeTip(plot);
      rowsD.forEach(function (r, ri) {
        var top = m.t + rowH * ri + 8, cy = top + (3 * bar + 2 * gap) / 2;
        rowLabel(svg, m.l - 10, cy, r.label, narrow ? 16 : 0);
        measures.forEach(function (q, qi) {
          var v = r[q.key], y0 = top + qi * (bar + gap), w = Math.max(0, x(v) - x(0));
          var grp = el("g", { tabindex: 0, class: "viz-mark", "aria-label": r.label + ", " + q.label + ": " + v + "%" }, svg);
          el("rect", { x: x(0), y: y0 - gap / 2, width: x(100) - x(0) + m.r, height: bar + gap, fill: "transparent" }, grp);
          // 4px rounded data end, square at the baseline
          var rr = Math.min(4, w / 2, bar / 2);
          var d = "M" + x(0) + "," + y0 + "h" + (w - rr) + "a" + rr + "," + rr + " 0 0 1 " + rr + "," + rr +
            "v" + (bar - 2 * rr) + "a" + rr + "," + rr + " 0 0 1 " + (-rr) + "," + rr + "h" + (-(w - rr)) + "z";
          if (w > 0.5) el("path", { d: d, fill: q.color, class: "viz-bar" }, grp);
          txt(svg, x(v) + 5, y0 + bar - 1, Math.round(v) + "%", { class: "viz-value" });
          function show() {
            var b = svg.getBoundingClientRect();
            tip.show(x(v) * b.width / W, (y0 + bar / 2) * b.height / H, r.label, [
              { color: q.color, box: true, value: v.toFixed(1) + "%", label: q.label },
              { value: String(r.seeds), label: r.seeds > 1 ? "seeds" : "seed" }]);
          }
          grp.addEventListener("pointerenter", show);
          grp.addEventListener("focus", show);
          grp.addEventListener("pointerleave", tip.hide);
          grp.addEventListener("blur", tip.hide);
        });
      });
    });
    table(box, ["training", "seeds", "usual: filled", "other: spoiled", "soup: taken out"],
      rowsD.map(function (r) { return [r.label, String(r.seeds), r.filled.toFixed(1) + "%", r.spoiled.toFixed(1) + "%", r.taken.toFixed(1) + "%"]; }));
  }

  var charts = { curves: curvesChart, seeds: seedsChart, jam: jamChart };
  document.querySelectorAll("[data-chart]").forEach(function (box) {
    var f = charts[box.getAttribute("data-chart")];
    if (f) f(box);
  });
})();
