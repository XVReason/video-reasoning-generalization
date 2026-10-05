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

  /* ---------- visual domain generalization chart */
  var VDG = {
    labels: ["VBVR-Bench", "VIPER", "Gen-ViRe", "V-Reason", "VideoThink", "Average"],
    wan: { base: [30.1, 4.3, 28.4, 14.3, 13.6, 22.6], ft: [38.0, 10.6, 38.1, 26.4, 15.4, 30.3] },
    ltx: { base: [28.7, 0.0, 24.2, 0.0, 17.9, 19.6], ft: [33.0, 2.1, 33.4, 0.0, 21.0, 23.6] },
    max: 45
  };
  var chart = $("#vdg-chart");
  if (chart) {
    var html = "", lab = "";
    VDG.labels.forEach(function (l, i) {
      var avg = i === VDG.labels.length - 1 ? " avg" : "";
      html += '<div class="grp' + avg + '"><div class="bar base"><span></span></div><div class="bar ft"><span></span></div></div>';
      lab += '<div class="' + avg.trim() + '">' + l + "</div>";
    });
    chart.innerHTML = html;
    var labels = document.createElement("div");
    labels.className = "bar-labels";
    labels.innerHTML = lab;
    chart.parentNode.appendChild(labels);

    var shown = false, current = "wan";
    function draw(set) {
      current = set;
      $$(".grp", chart).forEach(function (g, i) {
        [["base", VDG[set].base[i]], ["ft", VDG[set].ft[i]]].forEach(function (pair) {
          var b = $(".bar." + pair[0], g);
          b.style.height = shown ? (100 * pair[1] / VDG.max) + "%" : "0";
          $("span", b).textContent = pair[1].toFixed(1);
        });
      });
    }
    draw("wan");
    var cio = "IntersectionObserver" in window ? new IntersectionObserver(function (es) {
      if (es[0].isIntersecting) { shown = true; draw(current); cio.disconnect(); }
    }, { threshold: 0.3 }) : null;
    if (cio) { cio.observe(chart); } else { shown = true; draw("wan"); }

    $$("[data-chart-toggle] button").forEach(function (b) {
      b.addEventListener("click", function () {
        $$("[data-chart-toggle] button").forEach(function (x) { x.classList.toggle("on", x === b); });
        shown = true;
        draw(b.getAttribute("data-set"));
      });
    });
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
