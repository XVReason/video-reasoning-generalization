/* XVReason project page */
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* ---------- Figure 3 is a fixed 1100x412 layout; scale it to its card */
  var wrap = $(".fig3-wrap"), fig = $(".fig3");
  function fitFig3() {
    if (!wrap || !fig) return;
    var k = Math.min(1, wrap.parentElement.clientWidth / 1100);
    fig.style.transform = "scale(" + k + ")";
    fig.style.transformOrigin = "0 0";
    wrap.style.height = (412 * k) + "px";
    wrap.style.width = (1100 * k) + "px";
  }
  fitFig3();
  window.addEventListener("resize", fitFig3);

  /* ---------- videos play only while on screen */
  var videos = $$("video");
  if ("IntersectionObserver" in window) {
    var vio = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting) { e.target.play().catch(function () {}); } else { e.target.pause(); }
      });
    }, { rootMargin: "150px" });
    videos.forEach(function (v) { vio.observe(v); });
  } else {
    videos.forEach(function (v) { v.play().catch(function () {}); });
  }

  /* ---------- reveal on scroll */
  var rev = $$(".reveal");
  if ("IntersectionObserver" in window) {
    var rio = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); rio.unobserve(e.target); } });
    }, { rootMargin: "0px 0px -8% 0px" });
    rev.forEach(function (el) { rio.observe(el); });
  } else {
    rev.forEach(function (el) { el.classList.add("in"); });
  }

  /* ---------- sticky nav: border when stuck, highlight the current section */
  var nav = $("#nav"), links = $$("#nav a");
  var targets = links.map(function (a) { return $(a.getAttribute("href")); });
  function onScroll() {
    nav.classList.toggle("stuck", nav.getBoundingClientRect().top <= 0 && window.scrollY > 10);
    var y = window.scrollY + 120, cur = -1;
    targets.forEach(function (t, i) { if (t && t.offsetTop <= y) cur = i; });
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) cur = targets.length - 1;
    links.forEach(function (a, i) {
      var on = i === cur;
      if (on && !a.classList.contains("on")) {
        a.parentElement.scrollTo({ left: a.offsetLeft - a.parentElement.clientWidth / 2 + a.clientWidth / 2, behavior: "smooth" });
      }
      a.classList.toggle("on", on);
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ---------- domain tabs */
  $$("[data-tabs]").forEach(function (box) {
    var btns = $$("[data-tab]", box), panels = $$("[data-panel]", box);
    btns.forEach(function (b) {
      b.addEventListener("click", function () {
        btns.forEach(function (x) { x.classList.toggle("on", x === b); });
        panels.forEach(function (p) {
          var on = p.getAttribute("data-panel") === b.getAttribute("data-tab");
          p.classList.toggle("on", on);
          $$("video", p).forEach(function (v) { if (!on) v.pause(); });
        });
      });
    });
  });

  /* ---------- before/after sliders */
  $$(".cmp").forEach(function (c) {
    var drag = false;
    function set(x) {
      var r = c.getBoundingClientRect();
      var p = Math.max(0, Math.min(100, 100 * (x - r.left) / r.width));
      c.style.setProperty("--pos", p + "%");
    }
    c.addEventListener("pointerdown", function (e) { drag = true; c.setPointerCapture(e.pointerId); set(e.clientX); });
    c.addEventListener("pointermove", function (e) { if (drag || e.pointerType === "mouse") set(e.clientX); });
    c.addEventListener("pointerup", function () { drag = false; });
    c.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") c.style.setProperty("--pos", "50%"); });
  });

  /* ---------- grouped bar charts (numbers from the paper and rebuttal); toggles pick the data set */
  var C = { base: "#c9d1dc", c1: "#0a5bd3", c2: "#86aaea", c3: "#3a8f7c", c4: "#e0801d" };
  /* visual shift: original and shifted inputs of the same items, drawn side by side on one scale */
  var VDG = {
    "wan.orig": [[37.1, 2.1, 30.1, 0.0, 9.9, 23.8], [61.8, 8.5, 45.9, 28.6, 12.3, 42.8]],
    "wan.shift": [[30.1, 4.3, 28.4, 14.3, 13.6, 22.6], [38.0, 10.6, 38.1, 26.4, 15.4, 30.3]],
    "ltx.orig": [[35.1, 0.0, 28.6, 0.0, 15.4, 23.1], [53.0, 2.1, 39.7, 14.3, 21.0, 36.2]],
    "ltx.shift": [[28.7, 0.0, 24.2, 0.0, 17.9, 19.6], [33.0, 2.1, 33.4, 0.0, 21.0, 23.6]]
  };
  function vdg(input) {
    return {
      max: 65, avgLast: true, state: { bb: "wan" },
      groups: ["VBVR-Bench", "VIPER", "Gen-ViRe", "V-Reason", "VideoThink", "Average"],
      data: function (st) {
        var D = VDG[st.bb + "." + input];
        return [{ name: "Base", color: C.base, v: D[0] }, { name: "Reasoning FT", color: C.c1, v: D[1] }];
      }
    };
  }
  var CHARTS = {
    "vdg-orig": vdg("orig"),
    "vdg-shift": vdg("shift"),
    "beyond-chart": {
      max: 75, avgLast: true, state: { bb: "wan" },
      groups: ["Perception", "Embodiment", "Simulation", "Average"],
      data: function (st) {
        if (st.bb === "ltx") return [
          { name: "Base", color: C.base, v: [28.8, 35.2, 58.7, 40.9] },
          { name: "VBVR", color: C.c1, v: [36.5, 39.3, 66.0, 47.3] },
          { name: "VBVR, revised prompts", color: C.c2, v: [39.8, 36.2, 65.7, 47.2] }
        ];
        return [
          { name: "Base", color: C.base, v: [32.5, 40.7, 62.0, 45.1] },
          { name: "VBVR", color: C.c1, v: [46.2, 49.1, 68.6, 54.6] },
          { name: "VBVR, revised prompts", color: C.c2, v: [46.4, 51.1, 68.7, 55.4] },
          { name: "VBVR + 5 sources", color: C.c3, v: [42.5, 51.4, 66.0, 53.3] },
          { name: "Non-VBVR only", color: C.c4, v: [38.5, 49.2, 64.4, 50.7] }
        ];
      }
    },
    "lm-chart": {
      max: 75, state: {},
      groups: ["Reasoning", "Perception", "Embodiment", "Simulation"],
      data: function () {
        return [
          { name: "Base", color: C.base, v: [27.2, 32.5, 40.7, 62.0] },
          { name: "DiT only", color: C.c1, v: [43.2, 42.0, 48.9, 68.0] },
          { name: "DiT + UMT5", color: C.c2, v: [43.9, 44.4, 49.8, 65.5] },
          { name: "UMT5 only", color: C.c3, v: [37.2, 42.2, 53.7, 62.5] }
        ];
      }
    }
  };

  Object.keys(CHARTS).forEach(function (id) {
    var el = document.getElementById(id), cfg = CHARTS[id];
    if (!el) return;
    var n = cfg.groups.length, shown = false;
    el.style.gridTemplateColumns = "repeat(" + n + ", 1fr)";
    var labels = document.createElement("div");
    labels.className = "bar-labels";
    labels.style.gridTemplateColumns = el.style.gridTemplateColumns;
    labels.innerHTML = cfg.groups.map(function (g, i) {
      return '<div class="' + (cfg.avgLast && i === n - 1 ? "avg" : "") + '">' + g + "</div>";
    }).join("");
    el.parentNode.appendChild(labels);
    var legend = document.querySelector('[data-legend="' + id + '"]');

    function draw() {
      var series = cfg.data(cfg.state);
      el.classList.toggle("dense", series.length > 3);
      el.innerHTML = cfg.groups.map(function (g, i) {
        return '<div class="grp' + (cfg.avgLast && i === n - 1 ? " avg" : "") + '">' + series.map(function (s) {
          return '<div class="bar" style="background:' + s.color + '" data-h="' + (100 * s.v[i] / cfg.max) +
            '"><span>' + s.v[i].toFixed(1) + "</span></div>";
        }).join("") + "</div>";
      }).join("");
      if (legend) legend.innerHTML = series.map(function (s) {
        return '<span class="li"><span class="sw" style="background:' + s.color + '"></span>' + s.name + "</span>";
      }).join("");
      var gain = document.querySelector('[data-gain="' + id + '"]');
      if (gain) gain.textContent = "avg. +" + (series[1].v[n - 1] - series[0].v[n - 1]).toFixed(1);
    }
    function grow() { $$(".bar", el).forEach(function (b) { b.style.height = b.getAttribute("data-h") + "%"; }); }
    draw();
    cfg.redraw = function () {
      draw();
      if (shown) requestAnimationFrame(function () { requestAnimationFrame(grow); });
    };
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) {
        if (es[0].isIntersecting) { shown = true; grow(); io.disconnect(); }
      }, { threshold: 0.3 });
      io.observe(el);
    } else { shown = true; grow(); }
  });

  /* ---------- toggles: charts redraw, the ReasonGraft table swaps its body */
  $$("[data-for]").forEach(function (seg) {
    var ids = seg.getAttribute("data-for").split(" "), key = seg.getAttribute("data-key");
    $$("button", seg).forEach(function (b) {
      b.addEventListener("click", function () {
        $$("button", seg).forEach(function (x) { x.classList.toggle("on", x === b); });
        var set = b.getAttribute("data-set");
        ids.forEach(function (id) {
          if (CHARTS[id]) { CHARTS[id].state[key] = set; CHARTS[id].redraw(); return; }
          $$("#" + id + " tbody").forEach(function (tb) { tb.hidden = tb.getAttribute("data-set") !== set; });
        });
      });
    });
  });

  /* ---------- ReasonGraft validation sweep: one small line chart per domain */
  var sweep = $("#graft-sweep");
  if (sweep) {
    var RATIOS = ["1:9", "3:7", "5:5", "7:3", "9:1"];
    var SW = [
      { name: "Perception", wan: [77.3, 77.6, 76.7, 69.7, 51.1], ltx: [67.2, 63.8, 55.3, 46.8, 38.8] },
      { name: "Embodiment", wan: [74.5, 77.1, 75.6, 77.0, 76.8], ltx: [68.4, 70.5, 69.6, 68.0, 61.4] },
      { name: "Simulation", wan: [66.4, 67.6, 66.9, 64.7, 62.4], ltx: [66.6, 66.5, 65.6, 59.1, 57.9] }
    ];
    var W = 300, H = 210, L = 34, R = 14, T = 16, B = 30;
    sweep.innerHTML = SW.map(function (d) {
      var all = d.wan.concat(d.ltx);
      var lo = Math.floor(Math.min.apply(null, all) / 5) * 5, hi = Math.ceil(Math.max.apply(null, all) / 5) * 5;
      var step = hi - lo > 20 ? 10 : 5;
      lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
      var x = function (i) { return L + i * (W - L - R) / 4; };
      var y = function (v) { return T + (hi - v) * (H - T - B) / (hi - lo); };
      var s = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + d.name + ' validation sweep">';
      s += '<rect x="' + (x(1) - 22) + '" y="' + (T - 8) + '" width="44" height="' + (H - T - B + 16) + '" rx="9" fill="var(--warm-soft)"/>';
      for (var t = lo; t <= hi; t += step) {
        s += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + y(t) + '" y2="' + y(t) + '" stroke="var(--line)"/>';
        s += '<text x="' + (L - 7) + '" y="' + (y(t) + 4) + '" text-anchor="end" class="tick">' + t + "</text>";
      }
      RATIOS.forEach(function (r, i) {
        s += '<text x="' + x(i) + '" y="' + (H - 8) + '" text-anchor="middle" class="tick' + (i === 1 ? " on" : "") + '">' + r + "</text>";
      });
      [["ltx", "var(--warm)"], ["wan", "var(--accent)"]].forEach(function (p) {
        var v = d[p[0]];
        s += '<polyline fill="none" stroke="' + p[1] + '" stroke-width="2.4" stroke-linejoin="round" points="' +
          v.map(function (u, i) { return x(i) + "," + y(u); }).join(" ") + '"/>';
        v.forEach(function (u, i) {
          s += '<circle cx="' + x(i) + '" cy="' + y(u) + '" r="' + (i === 1 ? 4.8 : 3.2) + '" fill="' + (i === 1 ? p[1] : "#fff") +
            '" stroke="' + p[1] + '" stroke-width="2"><title>' + RATIOS[i] + ": " + u.toFixed(1) + "</title></circle>";
        });
        s += '<text x="' + x(1) + '" y="' + (y(v[1]) + (p[0] === "wan" ? -10 : 20)) + '" text-anchor="middle" class="val" fill="' + p[1] + '">' + v[1].toFixed(1) + "</text>";
      });
      return "<figure><figcaption>" + d.name + "</figcaption>" + s + "</svg></figure>";
    }).join("");
  }

  /* ---------- copy BibTeX */
  $$("[data-copy]").forEach(function (b) {
    b.addEventListener("click", function () {
      var t = $(b.getAttribute("data-copy")).innerText;
      navigator.clipboard.writeText(t).then(function () {
        b.textContent = "Copied";
        setTimeout(function () { b.textContent = "Copy"; }, 1500);
      });
    });
  });
})();
