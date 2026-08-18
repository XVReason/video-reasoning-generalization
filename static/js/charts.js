/* Minimal SVG chart helpers for the XVReason page (no dependencies). */
(function () {
  var NS = "http://www.w3.org/2000/svg";
  function el(n, a, t) { var e = document.createElementNS(NS, n); for (var k in a) e.setAttribute(k, a[k]); if (t != null) e.textContent = t; return e; }
  var FONT = "font-family:'Source Sans 3',-apple-system,Helvetica,Arial,sans-serif";
  var C = { base: "#b3aca0", reason: "#0f766e", rsub: "#5aa79c", isub: "#a9d3cb", indom: "#4b5563", ours: "#c2410c", full: "#4b5563", scale: ["#bfe0d9", "#5aa79c", "#0f766e"] };
  window.XV = { C: C };

  function niceMin(vals) { var m = Math.min.apply(null, vals); return Math.max(0, Math.floor((m - 5) / 10) * 10); }
  function niceMax(vals) { var m = Math.max.apply(null, vals); return Math.ceil((m + 4) / 10) * 10; }

  /* Simple bar chart. cats: [{label, value, color, mark?}] */
  window.XV.bars = function (target, opt) {
    var w = opt.w || 300, h = opt.h || 210, ml = 34, mr = 8, mt = opt.title ? 30 : 12, mb = 32;
    var vals = opt.cats.map(function (c) { return c.value; });
    var y0 = opt.ymin != null ? opt.ymin : niceMin(vals), y1 = opt.ymax != null ? opt.ymax : niceMax(vals);
    var svg = el("svg", { viewBox: "0 0 " + w + " " + h, style: "width:100%;height:auto;display:block;" + FONT });
    var pw = w - ml - mr, ph = h - mt - mb;
    var Y = function (v) { return mt + ph * (1 - (v - y0) / (y1 - y0)); };
    if (opt.title) svg.appendChild(el("text", { x: ml + pw / 2, y: 18, "text-anchor": "middle", "font-size": 13.5, "font-weight": 700, fill: "#17202a" }, opt.title));
    // gridlines
    var step = (y1 - y0) <= 30 ? 5 : 10;
    for (var g = y0; g <= y1 + 1e-6; g += step) {
      svg.appendChild(el("line", { x1: ml, x2: w - mr, y1: Y(g), y2: Y(g), stroke: "#eae5db", "stroke-width": 1 }));
      svg.appendChild(el("text", { x: ml - 6, y: Y(g) + 4, "text-anchor": "end", "font-size": 10.5, fill: "#8a8478" }, g));
    }
    var n = opt.cats.length, slot = pw / n, bw = Math.min(slot * 0.66, 46);
    opt.cats.forEach(function (c, i) {
      var x = ml + slot * i + (slot - bw) / 2, y = Y(c.value);
      svg.appendChild(el("rect", { x: x, y: y, width: bw, height: Y(y0) - y, fill: c.color, rx: 1.5 }));
      svg.appendChild(el("text", { x: x + bw / 2, y: y - 5, "text-anchor": "middle", "font-size": 11.5, "font-weight": 700, fill: "#17202a" }, c.value.toFixed(1)));
      if (c.mark) svg.appendChild(el("text", { x: x + bw + 3, y: y - 4, "font-size": 12, fill: C.ours }, c.mark));
      svg.appendChild(el("text", { x: x + bw / 2, y: h - mb + 15, "text-anchor": "middle", "font-size": 10.5, fill: "#55606d" }, c.label));
    });
    // baseline axis
    svg.appendChild(el("line", { x1: ml, x2: w - mr, y1: Y(y0), y2: Y(y0), stroke: "#8a8478", "stroke-width": 1 }));
    // delta bracket (optional): from cat index a to b
    if (opt.delta) {
      var a = opt.delta[0], b = opt.delta[1], color = opt.delta[2] || C.reason;
      var xa = ml + slot * a + slot / 2, xb = ml + slot * b + slot / 2;
      var ytop = Math.min(Y(opt.cats[a].value), Y(opt.cats[b].value)) - 22;
      svg.appendChild(el("path", { d: "M" + xa + " " + (ytop + 8) + " V" + ytop + " H" + xb + " V" + (ytop + 8), fill: "none", stroke: color, "stroke-width": 1.2 }));
      var d = opt.cats[b].value - opt.cats[a].value;
      svg.appendChild(el("text", { x: (xa + xb) / 2, y: ytop - 4, "text-anchor": "middle", "font-size": 11.5, "font-weight": 700, fill: color }, (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(1)));
    }
    target.appendChild(svg);
    return svg;
  };

  /* Grouped bars. groups: [label...], series: [{name,color,values}] */
  window.XV.grouped = function (target, opt) {
    var w = opt.w || 300, h = opt.h || 210, ml = 34, mr = 8, mt = opt.title ? 30 : 12, mb = opt.sub ? 44 : 30;
    var all = [].concat.apply([], opt.series.map(function (s) { return s.values; }));
    var y0 = opt.ymin != null ? opt.ymin : niceMin(all), y1 = opt.ymax != null ? opt.ymax : niceMax(all);
    var svg = el("svg", { viewBox: "0 0 " + w + " " + h, style: "width:100%;height:auto;display:block;" + FONT });
    var pw = w - ml - mr, ph = h - mt - mb;
    var Y = function (v) { return mt + ph * (1 - (v - y0) / (y1 - y0)); };
    if (opt.title) svg.appendChild(el("text", { x: ml + pw / 2, y: 18, "text-anchor": "middle", "font-size": 13.5, "font-weight": 700, fill: "#17202a" }, opt.title));
    var step = (y1 - y0) <= 30 ? 5 : 10;
    for (var g = y0; g <= y1 + 1e-6; g += step) {
      svg.appendChild(el("line", { x1: ml, x2: w - mr, y1: Y(g), y2: Y(g), stroke: "#eae5db" }));
      svg.appendChild(el("text", { x: ml - 6, y: Y(g) + 4, "text-anchor": "end", "font-size": 10.5, fill: "#8a8478" }, g));
    }
    var G = opt.groups.length, S = opt.series.length, slot = pw / G, bw = Math.min(slot * 0.8 / S, 30);
    opt.groups.forEach(function (gl, gi) {
      var x0 = ml + slot * gi + (slot - bw * S) / 2;
      opt.series.forEach(function (s, si) {
        var v = s.values[gi], x = x0 + si * bw, y = Y(v);
        svg.appendChild(el("rect", { x: x + 1, y: y, width: bw - 2, height: Y(y0) - y, fill: s.color, rx: 1.5 }));
        svg.appendChild(el("text", { x: x + bw / 2, y: y - 4, "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#17202a" }, v.toFixed(1)));
      });
      svg.appendChild(el("text", { x: x0 + bw * S / 2, y: h - mb + 15, "text-anchor": "middle", "font-size": 10.5, fill: "#55606d" }, gl));
    });
    if (opt.sub) opt.sub.forEach(function (s) { // [label, fromGroup, toGroup]
      var xa = ml + slot * s[1] + slot * 0.1, xb = ml + slot * s[2] + slot * 0.9, yy = h - 8;
      svg.appendChild(el("path", { d: "M" + xa + " " + (yy - 6) + " V" + yy + " H" + xb + " V" + (yy - 6), fill: "none", stroke: "#8a8478" }));
      svg.appendChild(el("text", { x: (xa + xb) / 2, y: yy - 3, "text-anchor": "middle", "font-size": 10.5, fill: "#55606d", style: "paint-order:stroke;stroke:#fff;stroke-width:5" }, s[0]));
    });
    svg.appendChild(el("line", { x1: ml, x2: w - mr, y1: Y(y0), y2: Y(y0), stroke: "#8a8478" }));
    target.appendChild(svg);
    return svg;
  };

  /* Dot-line chart: cats labels, series [{name,color,values}] with zero line */
  window.XV.dotline = function (target, opt) {
    var w = opt.w || 420, h = opt.h || 220, ml = 40, mr = 12, mt = opt.title ? 30 : 12, mb = 40;
    var all = [].concat.apply([], opt.series.map(function (s) { return s.values; }));
    var y0 = Math.floor((Math.min.apply(null, all) - 6) / 20) * 20, y1 = Math.ceil((Math.max.apply(null, all) + 8) / 20) * 20;
    var svg = el("svg", { viewBox: "0 0 " + w + " " + h, style: "width:100%;height:auto;display:block;" + FONT });
    var pw = w - ml - mr, ph = h - mt - mb;
    var Y = function (v) { return mt + ph * (1 - (v - y0) / (y1 - y0)); };
    var X = function (i) { return ml + pw * (i + 0.5) / opt.cats.length; };
    if (opt.title) svg.appendChild(el("text", { x: ml + pw / 2, y: 18, "text-anchor": "middle", "font-size": 13.5, "font-weight": 700, fill: "#17202a" }, opt.title));
    for (var g = y0; g <= y1 + 1e-6; g += 20) {
      svg.appendChild(el("line", { x1: ml, x2: w - mr, y1: Y(g), y2: Y(g), stroke: g === 0 ? "#8a8478" : "#eae5db", "stroke-width": g === 0 ? 1.2 : 1 }));
      svg.appendChild(el("text", { x: ml - 6, y: Y(g) + 4, "text-anchor": "end", "font-size": 10.5, fill: "#8a8478" }, (g > 0 ? "+" : "") + g));
    }
    svg.appendChild(el("text", { x: ml + 4, y: Y(0) - 4, "font-size": 10, fill: "#8a8478" }, "base"));
    opt.series.forEach(function (s, si) {
      var d = s.values.map(function (v, i) { return (i ? "L" : "M") + X(i) + " " + Y(v); }).join(" ");
      svg.appendChild(el("path", { d: d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": si ? "5 4" : "" }));
      s.values.forEach(function (v, i) {
        var others = opt.series.filter(function (o) { return o !== s; }).map(function (o) { return o.values[i]; });
        var above = others.every(function (o) { return v >= o; });
        svg.appendChild(el("circle", { cx: X(i), cy: Y(v), r: 4, fill: s.color }));
        svg.appendChild(el("text", { x: X(i), y: Y(v) + (above ? -8 : 16), "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: s.color }, (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1)));
      });
    });
    opt.cats.forEach(function (c, i) {
      c.split("\n").forEach(function (line, k) {
        svg.appendChild(el("text", { x: X(i), y: h - mb + 15 + 12 * k, "text-anchor": "middle", "font-size": 10.5, fill: "#55606d" }, line));
      });
    });
    target.appendChild(svg);
    return svg;
  };

  /* Legend row */
  window.XV.legend = function (target, items) {
    var d = document.createElement("div"); d.className = "legend";
    items.forEach(function (it) {
      var s = document.createElement("span"); s.className = "lg";
      var sw = document.createElement("i"); sw.style.background = it[1]; s.appendChild(sw); s.appendChild(document.createTextNode(it[0])); d.appendChild(s);
    });
    target.appendChild(d);
  };

  /* Heatmap of relative deltas (ported from the paper's figure script) */
  window.XV.heatmap = function (target, opt) {
    var COLS = opt.cols, ROWS = opt.rows, BASE = opt.base, ABS = opt.abs, CLIP = 40;
    var D = ABS.map(function (row) { return row.map(function (v, j) { return 100 * (v - BASE[j]) / BASE[j]; }); });
    var offMean = D.map(function (row, i) { var s = 0, n = 0; row.forEach(function (d, j) { if (i !== j) { s += d; n++; } }); return s / n; });
    var TEAL = [0x0f, 0x76, 0x6e], CREAM = [0xfb, 0xf9, 0xf3], TERRA = [0xc2, 0x5c, 0x33];
    function mix(a, b, t) { return a.map(function (x, i) { return Math.round(x + (b[i] - x) * t); }); }
    function col(d) { var t = Math.max(-1, Math.min(1, d / CLIP)); var c = t < 0 ? mix(CREAM, TEAL, -t) : mix(CREAM, TERRA, t); return "rgb(" + c.join(",") + ")"; }
    function txtCol(d) { return Math.abs(d) > 0.72 * CLIP ? "#ffffff" : "#333333"; }
    function fmt(d) { return (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(1) + "%"; }
    var CS = 96, GAP = 2, ML = 126, MT = 78, MGAP = 26;
    var W = ML + 4 * (CS + GAP) + MGAP + CS + 8, H = MT + 4 * (CS + GAP) + 88;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, style: "width:100%;height:auto;display:block;" + FONT });
    svg.appendChild(el("text", { x: ML + 2 * (CS + GAP) - GAP / 2, y: 18, "text-anchor": "middle", "font-size": 17, "font-weight": "bold", fill: "#1c1c1e" }, "Evaluation benchmark"));
    var yc = MT + 2 * (CS + GAP) - GAP / 2;
    svg.appendChild(el("text", { x: 18, y: yc, "text-anchor": "middle", "font-size": 17, "font-weight": "bold", fill: "#1c1c1e", transform: "rotate(-90 18 " + yc + ")" }, "Fine-tuning domain"));
    COLS.forEach(function (c, j) {
      var x = ML + j * (CS + GAP) + CS / 2;
      svg.appendChild(el("text", { x: x, y: MT - 30, "text-anchor": "middle", "font-size": 15.5, "font-weight": "bold", fill: "#333" }, c));
      svg.appendChild(el("text", { x: x, y: MT - 12, "text-anchor": "middle", "font-size": 13, fill: "#888" }, "base " + BASE[j].toFixed(1)));
    });
    var mx = ML + 4 * (CS + GAP) + MGAP + CS / 2;
    svg.appendChild(el("text", { x: mx, y: MT - 30, "text-anchor": "middle", "font-size": 15.5, "font-weight": "bold", fill: "#333" }, "Mean"));
    svg.appendChild(el("text", { x: mx, y: MT - 12, "text-anchor": "middle", "font-size": 13, fill: "#888" }, "off-diagonal"));
    ROWS.forEach(function (r, i) {
      var y = MT + i * (CS + GAP);
      svg.appendChild(el("text", { x: ML - 12, y: y + CS / 2 + 5, "text-anchor": "end", "font-size": 15.5, "font-weight": "bold", fill: "#333" }, r));
      D[i].forEach(function (d, j) {
        var x = ML + j * (CS + GAP);
        svg.appendChild(el("rect", { x: x, y: y, width: CS, height: CS, fill: col(d) }));
        if (i === j && i !== 0) svg.appendChild(el("rect", { x: x + 1.25, y: y + 1.25, width: CS - 2.5, height: CS - 2.5, fill: "none", stroke: "#1c1c1e", "stroke-width": 2.5 }));
        svg.appendChild(el("text", { x: x + CS / 2, y: y + CS / 2 + 5, "text-anchor": "middle", "font-size": 13.5, "font-weight": "bold", fill: txtCol(d), style: "font-variant-numeric:tabular-nums" }, fmt(d)));
      });
      var xm = ML + 4 * (CS + GAP) + MGAP;
      svg.appendChild(el("rect", { x: xm, y: y, width: CS, height: CS, fill: col(offMean[i]) }));
      svg.appendChild(el("text", { x: xm + CS / 2, y: y + CS / 2 + 5, "text-anchor": "middle", "font-size": 13.5, "font-weight": "bold", fill: txtCol(offMean[i]), style: "font-variant-numeric:tabular-nums" }, fmt(offMean[i])));
    });
    svg.appendChild(el("rect", { x: ML - 3.5, y: MT - 3.5, width: 4 * (CS + GAP) - GAP + 7, height: CS + 7, fill: "none", stroke: "#1c1c1e", "stroke-width": 3 }));
    svg.appendChild(el("rect", { x: ML + 4 * (CS + GAP) + MGAP - 3.5, y: MT - 3.5, width: CS + 7, height: CS + 7, fill: "none", stroke: "#1c1c1e", "stroke-width": 3 }));
    var by = MT + 4 * (CS + GAP) + 20, bx = ML, bw = 4 * (CS + GAP) - GAP, bh = 12;
    for (var k = 0; k < 120; k++) { var dd = -CLIP + (2 * CLIP) * k / 119; svg.appendChild(el("rect", { x: bx + bw * k / 120, y: by, width: bw / 120 + 0.5, height: bh, fill: col(dd) })); }
    svg.appendChild(el("rect", { x: bx, y: by, width: bw, height: bh, fill: "none", stroke: "#999", "stroke-width": 0.75 }));
    [["−" + CLIP + "%", bx, "start"], ["0", bx + bw / 2, "middle"], ["+" + CLIP + "%", bx + bw, "end"]].forEach(function (p) {
      svg.appendChild(el("text", { x: p[1], y: by + bh + 17, "text-anchor": p[2], "font-size": 13, fill: "#666" }, p[0]));
    });
    svg.appendChild(el("text", { x: bx + bw / 2, y: by + bh + 36, "text-anchor": "middle", "font-size": 13, fill: "#666" }, "relative Δ over baseline (clipped at ±40%)"));
    target.appendChild(svg);
    return svg;
  };
})();
