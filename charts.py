"""
charts.py - interactive line charts for the Streamlit app.

Plotly.js in an HTML component, so the hover behaviour can be customised:
  - the mouse wheel scrolls the page; Shift + wheel zooms; drag pans; double-click resets
  - Shift + drag stretches the axes: right/left zooms time in/out, up/down zooms height in/out
  - while hovering: a dotted vertical line at the date, one dot per line in the line's colour,
    and a value box fixed at the bottom right of the plot area
  - everything disappears when the mouse leaves the chart
Touch screens: tap for values, swipe sideways to move in time, pinch to zoom on time, double-tap to
reset; up/down swipes scroll the page, and the y-axis always fits the lines shown.
Phones: a slider right under the x-axis shows the date line and values, like hovering does on a computer.
"""
import json

import numpy as np
import streamlit.components.v1 as components

COLORS = {  # per theme; the light palette follows the app's colours (design sketch B)
    "dark": {"Strategy": "#83c9ff", "Signal off": "#9ad1b8", "70/30 SPY/AGG": "#0068c9", "SPY": "#ff8c8c",
             "Buffett Indicator": "#83c9ff", "Threshold": "#ff8c8c"},
    "light": {"Strategy": "#2F6F5E", "Signal off": "#7FA99B", "70/30 SPY/AGG": "#1B2A41", "SPY": "#C08A3E",
              "Buffett Indicator": "#1B2A41", "Threshold": "#B4533C"},
}
FALLBACK = {"dark": ["#83c9ff", "#0068c9", "#ff8c8c", "#7defa1", "#ffd16a", "#c9a0ff"],
            "light": ["#1B2A41", "#2F6F5E", "#C08A3E", "#B4533C", "#6A7FA8", "#8E7CC3"]}

THEMES = {
    "dark": dict(font="#fafafa", grid="rgba(250,250,250,0.10)", box_bg="rgba(20,22,28,0.92)",
                 box_border="rgba(250,250,250,0.25)", spike="rgba(250,250,250,0.6)",
                 shade="rgba(250,250,250,0.06)", dot_edge="#0e1117", grid2="rgba(250,250,250,0.22)"),
    "light": dict(font="#1B2A41", grid="rgba(27,42,65,0.10)", box_bg="rgba(250,249,245,0.97)",
                  box_border="rgba(27,42,65,0.22)", spike="rgba(27,42,65,0.55)",
                  shade="rgba(27,42,65,0.06)", dot_edge="#EFEDE6", grid2="rgba(27,42,65,0.18)"),
}

TEMPLATE = r"""
<div id="wrap" style="position:relative;width:100%;height:__H__px;">
  <div id="ttl" style="display:none;font:600 15px 'Source Sans Pro',sans-serif;color:__FONT__;padding:2px 4px 0;line-height:1.3;"></div>
  <div id="chart" style="width:100%;height:__H__px;"></div>
  <div id="scrub" style="display:none;position:relative;height:24px;cursor:pointer;">
    <div id="track" style="position:absolute;top:11px;height:2px;border-radius:1px;background:__GRID2__;"></div>
    <div id="thumb" style="position:absolute;top:4px;width:16px;height:16px;margin-left:-8px;border-radius:50%;
         box-sizing:border-box;background:#fff;border:1.5px solid __FONT__;box-shadow:0 1px 3px rgba(0,0,0,0.15);
         transition:background 0.15s ease,transform 0.15s ease;"></div>
  </div>
  <div id="cap" style="display:none;font:11px 'Source Sans Pro',sans-serif;color:__FONT__;opacity:0.7;
       white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:1px 0 0;"></div>
  <div id="vline" style="position:absolute;display:none;pointer-events:none;z-index:5;width:1.5px;margin-left:-0.75px;
       background:repeating-linear-gradient(to bottom,__SPIKE__ 0 3px,transparent 3px 6px);"></div>
  <div id="dots" style="position:absolute;top:0;left:0;z-index:6;"></div>
  <div id="box" style="position:absolute;display:none;pointer-events:none;z-index:7;padding:8px 12px;border-radius:6px;
       font:13px 'Source Sans Pro',sans-serif;line-height:1.55;color:__FONT__;
       background:__BOXBG__;border:1px solid __BOXBORDER__;white-space:nowrap;"></div>
</div>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script>
const D = __DATA__;
const n = D.series.length;
const traces = D.series.map(s => ({x: D.x, y: s.y, name: s.name, mode: "lines", type: "scatter",
                                   line: {color: s.color, width: 1.6, dash: s.dash, shape: s.shape}, hoverinfo: "none"}));
const shapes = D.shade.map(r => ({type: "rect", xref: "x", yref: "paper", x0: r[0], x1: r[1], y0: 0, y1: 1,
                                  fillcolor: D.shadeColor, line: {width: 0}, layer: "below"}));
const layout = {
  title: {text: D.title, x: 0, xanchor: "left", font: {size: 16}},
  height: D.height, margin: {l: 60, r: 20, t: 70, b: 40},
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: {color: D.font, family: "'Source Sans Pro', sans-serif"},
  hovermode: "x", dragmode: "pan", showlegend: true,
  legend: {orientation: "h", x: 0, y: 1.02, yanchor: "bottom"},
  xaxis: {gridcolor: D.grid, zeroline: false, showspikes: false},
  yaxis: {gridcolor: D.grid, zeroline: false, tickformat: D.tickformat, title: {text: D.ytitle},
          showspikes: false},
  shapes: shapes,
};
const div = document.getElementById("chart");
const vline = document.getElementById("vline");
const box = document.getElementById("box");
const dotsWrap = document.getElementById("dots");
const dots = D.series.map(s => {
  const d = document.createElement("div");
  d.style.cssText = "position:absolute;display:none;pointer-events:none;width:10px;height:10px;" +
                    "border-radius:50%;transform:translate(-50%,-50%);background:" + s.color +
                    ";border:2px solid " + D.dotEdge + ";";
  dotsWrap.appendChild(d);
  return d;
});
// Phones and tablets: title above the chart (wraps), tighter margins, smaller text, no toolbar.
// Touch screens: dragging scrolls the page instead of moving the chart; tap a point to see the values.
const narrow = window.innerWidth < 640;
const touch = !!(window.matchMedia && window.matchMedia("(pointer: coarse)").matches);
const ttl = document.getElementById("ttl");
if (narrow) {
  ttl.textContent = D.title;
  ttl.style.display = "block";
  layout.title = {text: ""};
  layout.margin = {l: 44, r: 8, t: 40, b: 34};
  layout.font.size = 11;
  layout.legend.font = {size: 11};
  layout.yaxis.title = {text: ""};
  box.style.font = "11px 'Source Sans Pro',sans-serif";
  box.style.padding = "6px 8px";
  layout.margin.b = 24;                // the slider sits right under the date labels
  const scrubEl = document.getElementById("scrub"), capEl = document.getElementById("cap");
  scrubEl.style.display = "block";
  capEl.style.display = "block";
  capEl.textContent = "Swipe sideways to move in time, pinch to zoom, double tap to reset.";
  for (let fs = 11; fs > 8.5 && capEl.scrollWidth > capEl.clientWidth; fs -= 0.5) capEl.style.fontSize = fs + "px";
  const h = D.height - ttl.offsetHeight - 24 - capEl.offsetHeight;
  layout.height = h;
  div.style.height = h + "px";
}
if (touch) {
  layout.dragmode = false;
  layout.xaxis.fixedrange = true;      // all movement is handled by the touch code below
  layout.yaxis.fixedrange = true;
}
const config = {scrollZoom: false, displaylogo: false, responsive: true,     // Shift + wheel zooms (below)
                modeBarButtonsToRemove: ["select2d", "lasso2d"]};
if (touch || narrow) config.displayModeBar = false;

const fmt = v => D.pct ? (v * 100).toFixed(2) + "%" : v.toFixed(D.decimals) + D.suffix;
const fmtDate = x => new Date(String(x).slice(0, 10) + "T00:00:00Z")
  .toLocaleDateString("en-US", {month: "short", day: "numeric", year: "numeric", timeZone: "UTC"});

function placeBox(fl, xa, ya) {
  if (narrow) {
    box.style.right = box.style.bottom = "";
    box.style.left = (xa._offset + 6) + "px";
    box.style.top = (div.offsetTop + ya._offset + 6) + "px";
  } else {
    box.style.left = box.style.top = "";
    box.style.right = (fl.width - (xa._offset + xa._length) + 10) + "px";
    box.style.bottom = (fl.height - (ya._offset + ya._length) + 10) + "px";
  }
}

function hide() {
  vline.style.display = "none";
  box.style.display = "none";
  dots.forEach(d => d.style.display = "none");
}

const xs = D.x.map(v => Date.parse(v + "T00:00:00Z"));

Plotly.newPlot(div, traces, layout, config).then(() => {
  div.on("plotly_hover", ev => {
    const pts = ev.points.filter(p => p.curveNumber < n);
    if (!pts.length) return;
    const xa = pts[0].xaxis, ya = pts[0].yaxis;
    const px = xa._offset + xa.d2p(pts[0].x);
    vline.style.left = px + "px";
    vline.style.top = (div.offsetTop + ya._offset) + "px";
    vline.style.height = ya._length + "px";
    vline.style.display = "block";
    let html = "<b>" + fmtDate(pts[0].x) + "</b>";
    for (let i = 0; i < n; i++) {
      const p = pts.find(q => q.curveNumber === i);
      if (!p) { dots[i].style.display = "none"; continue; }
      dots[i].style.left = (xa._offset + xa.d2p(p.x)) + "px";
      dots[i].style.top = (div.offsetTop + ya._offset + ya.d2p(p.y)) + "px";
      const inside = p.y >= Math.min(...ya.range) && p.y <= Math.max(...ya.range);
      dots[i].style.display = inside ? "block" : "none";
      html += "<br><span style='color:" + D.series[i].color + "'>&#9473;&#9473;</span> " +
              D.series[i].name + " : " + fmt(p.y);
    }
    box.innerHTML = html;
    placeBox(div._fullLayout, xa, ya);
    box.style.display = "block";
  });
  div.on("plotly_unhover", hide);
  div.on("plotly_relayout", hide);
  document.getElementById("wrap").addEventListener("mouseleave", hide);
  // leaving the chart's frame (the chart lives in its own iframe): hide as well
  document.addEventListener("mouseout", e => { if (!e.relatedTarget) hide(); });
  document.documentElement.addEventListener("mouseleave", hide);
  window.addEventListener("blur", hide);
  const scrub = document.getElementById("scrub"), thumb = document.getElementById("thumb"),
        track = document.getElementById("track");
  document.addEventListener("touchstart", e => {
    if (!div.contains(e.target) && !scrub.contains(e.target)) hide();
  }, {passive: true});

  // ---- Phones: a slider under the x-axis does what hovering does on a computer ----------------
  function showAt(k) {
    const fl = div._fullLayout, xa = fl.xaxis, ya = fl.yaxis;
    const px = xa._offset + xa.l2p(xs[k]);
    vline.style.left = px + "px";
    vline.style.top = (div.offsetTop + ya._offset) + "px";
    vline.style.height = ya._length + "px";
    vline.style.display = "block";
    let html = "<b>" + fmtDate(D.x[k]) + "</b>";
    for (let i = 0; i < n; i++) {
      const y = D.series[i].y[k];
      if (div.data[i].visible === "legendonly" || y === null) { dots[i].style.display = "none"; continue; }
      dots[i].style.left = px + "px";
      dots[i].style.top = (div.offsetTop + ya._offset + ya.l2p(y)) + "px";
      const inside = y >= Math.min(...ya.range) && y <= Math.max(...ya.range);
      dots[i].style.display = inside ? "block" : "none";
      html += "<br><span style='color:" + D.series[i].color + "'>&#9473;&#9473;</span> " +
              D.series[i].name + " : " + fmt(y);
    }
    box.innerHTML = html;
    placeBox(fl, xa, ya);
    box.style.display = "block";
  }
  function nearest(l) {                    // index of the date closest to l (ms)
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] < l) lo = m; else hi = m; }
    return (l - xs[lo] < xs[hi] - l) ? lo : hi;
  }
  let scrubK = null, scrubbing = false;
  function placeScrub() {
    const xa = div._fullLayout.xaxis;
    track.style.left = xa._offset + "px";
    track.style.width = xa._length + "px";
    const r = xa.range.map(v => xa.r2l(v));
    if (scrubK === null || xs[scrubK] < r[0] || xs[scrubK] > r[1]) scrubK = nearest(Math.min(r[1], xs[xs.length - 1]));
    thumb.style.left = (xa._offset + xa.l2p(xs[scrubK])) + "px";
  }
  function scrubTo(clientX) {
    const xa = div._fullLayout.xaxis, rect = scrub.getBoundingClientRect();
    const p = Math.max(0, Math.min(xa._length, clientX - rect.left - xa._offset));
    const r = xa.range.map(v => xa.r2l(v));
    let k = nearest(xa.p2l(p));
    if (xs[k] < r[0] && k < xs.length - 1) k++;
    if (xs[k] > r[1] && k > 0) k--;
    scrubK = k;
    thumb.style.left = (xa._offset + xa.l2p(xs[k])) + "px";
    showAt(k);
  }
  if (narrow) {
    placeScrub();
    div.on("plotly_relayout", placeScrub);
    window.addEventListener("resize", () => setTimeout(placeScrub, 50));
    scrub.addEventListener("pointerdown", e => {
      scrubbing = true;
      scrub.setPointerCapture(e.pointerId);
      thumb.style.background = D.font;
      thumb.style.transform = "scale(1.15)";
      scrubTo(e.clientX);
      e.preventDefault();
    });
    scrub.addEventListener("pointermove", e => { if (scrubbing) scrubTo(e.clientX); });
    const end = () => { scrubbing = false; thumb.style.background = "#fff"; thumb.style.transform = ""; };
    scrub.addEventListener("pointerup", end);
    scrub.addEventListener("pointercancel", end);
  }

  // Shift + drag: stretch the axes around the point where the drag started.
  // Right = zoom in on time, left = zoom out; up = zoom in on height, down = zoom out.
  const wrap = document.getElementById("wrap");
  let drag = null, frame = null;
  wrap.addEventListener("mousedown", e => {
    if (!e.shiftKey || e.button !== 0) return;
    const fl = div._fullLayout, xa = fl.xaxis, ya = fl.yaxis;
    const rect = div.getBoundingClientRect();
    const px = e.clientX - rect.left - xa._offset, py = e.clientY - rect.top - ya._offset;
    if (px < 0 || px > xa._length || py < 0 || py > ya._length) return;   // only inside the plot area
    e.stopPropagation(); e.preventDefault();                               // keep Plotly's own drag-zoom out of it
    const xr = xa.range.map(v => xa.r2l(v)), yr = ya.range.map(v => ya.r2l(v));
    drag = {x0: e.clientX, y0: e.clientY, xr, yr, ax: xa.p2l(px), ay: ya.p2l(py)};
    wrap.style.cursor = "move";
    hide();
  }, true);
  window.addEventListener("mousemove", e => {
    if (!drag) return;
    e.preventDefault();
    const fx = Math.exp(-(e.clientX - drag.x0) / 150);   // drag right -> smaller time range (zoom in)
    const fy = Math.exp((e.clientY - drag.y0) / 150);    // drag up -> smaller value range (zoom in)
    const xa = div._fullLayout.xaxis;
    const nx = drag.xr.map(v => drag.ax + (v - drag.ax) * fx);
    const ny = drag.yr.map(v => drag.ay + (v - drag.ay) * fy);
    if (frame) cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      Plotly.relayout(div, {"xaxis.range": nx.map(v => xa.l2r(v)), "yaxis.range": ny});
      hide();
    });
  });
  window.addEventListener("mouseup", () => {
    if (!drag) return;
    drag = null;
    wrap.style.cursor = "";
  });

  // Mouse wheel: scrolls the page as usual; with Shift held it zooms the chart around the pointer.
  let wheelFrame = null, wheelPending = null;
  wrap.addEventListener("wheel", e => {
    if (!e.shiftKey || touch) return;                       // no Shift: let the page scroll
    const fl = div._fullLayout, xa = fl.xaxis, ya = fl.yaxis;
    const rect = div.getBoundingClientRect();
    const px = e.clientX - rect.left - xa._offset, py = e.clientY - rect.top - ya._offset;
    if (px < 0 || px > xa._length || py < 0 || py > ya._length) return;
    e.preventDefault();
    const delta = e.deltaY || e.deltaX;                     // Shift turns the wheel sideways in some browsers
    const f = Math.exp(Math.max(-0.5, Math.min(0.5, delta * 0.002)));   // wheel down = zoom out
    const base = wheelPending || {x: xa.range.map(v => xa.r2l(v)), y: ya.range.map(v => ya.r2l(v))};
    const ax = xa.p2l(px), ay = ya.p2l(py);
    wheelPending = {x: base.x.map(v => ax + (v - ax) * f), y: base.y.map(v => ay + (v - ay) * f)};
    if (wheelFrame) return;
    wheelFrame = requestAnimationFrame(() => {
      const w = wheelPending;
      wheelFrame = null; wheelPending = null;
      Plotly.relayout(div, {"xaxis.range": w.x.map(v => xa.l2r(v)), "yaxis.range": w.y});
      hide();
    });
  }, {passive: false});

  // ---- Touch screens ------------------------------------------------------------------
  // One finger sideways moves the chart in time; one finger up/down scrolls the page as usual.
  // Two fingers pinch to zoom in/out on time. Double-tap resets. The y-axis is never moved by
  // hand: it always fits the lines that are switched on, for the dates in view.
  if (!touch) return;
  const css = document.createElement("style");
  css.textContent = "#wrap, #wrap * { touch-action: pan-y !important; }";
  document.head.appendChild(css);
  document.addEventListener("gesturestart", e => e.preventDefault());

  const full = [xs[0], xs[xs.length - 1]];
  const minSpan = 30 * 864e5;                          // never closer than about one month
  function fitY(x0, x1) {
    let lo = Infinity, hi = -Infinity;
    div.data.forEach((tr, i) => {
      if (i >= n || tr.visible === "legendonly" || tr.visible === false) return;
      const y = D.series[i].y;
      for (let k = 0; k < xs.length; k++) {
        if (xs[k] < x0 || xs[k] > x1 || y[k] === null) continue;
        if (y[k] < lo) lo = y[k];
        if (y[k] > hi) hi = y[k];
      }
    });
    if (!isFinite(lo)) return null;
    const pad = (hi - lo || Math.abs(hi) || 1) * 0.06;
    return [lo - pad, hi + pad];
  }
  let pending = null, frameT = null;
  function setX(x0, x1) {
    let span = Math.min(Math.max(x1 - x0, minSpan), full[1] - full[0]);
    if (x0 < full[0]) x0 = full[0];
    if (x0 + span > full[1]) x0 = full[1] - span;    // stop at the ends: nothing more to show
    x1 = x0 + span;
    pending = {"xaxis.range": [x0, x1].map(v => new Date(v).toISOString().slice(0, 19).replace("T", " "))};
    const yr = fitY(x0, x1);
    if (yr) pending["yaxis.range"] = yr;
    if (frameT) return;
    frameT = requestAnimationFrame(() => { frameT = null; Plotly.relayout(div, pending); hide(); });
  }
  const curX = () => div._fullLayout.xaxis.range.map(v => div._fullLayout.xaxis.r2l(v));
  let g = null, lastTap = 0;
  wrap.addEventListener("touchstart", e => {
    if (scrub.contains(e.target)) { g = null; return; }      // the slider handles its own touches
    const xa = div._fullLayout.xaxis, rect = div.getBoundingClientRect();
    if (e.touches.length === 1) {
      const t0 = e.touches[0];
      g = {mode: "wait", x0: t0.clientX, y0: t0.clientY, xr: curX(), moved: false};
    } else if (e.touches.length === 2) {
      const [a, b] = e.touches;
      const cx = (a.clientX + b.clientX) / 2 - rect.left - xa._offset;
      g = {mode: "pinch", d0: Math.abs(a.clientX - b.clientX) || 1, xr: curX(), anchor: xa.p2l(cx),
           cx0: (a.clientX + b.clientX) / 2, moved: true};
      hide();
    }
  }, {passive: true, capture: true});
  wrap.addEventListener("touchmove", e => {
    if (!g) return;
    const xa = div._fullLayout.xaxis;
    const perPx = (g.xr[1] - g.xr[0]) / xa._length;
    if (g.mode === "pinch" && e.touches.length === 2) {
      e.preventDefault(); e.stopPropagation();
      const [a, b] = e.touches;
      const f = g.d0 / (Math.abs(a.clientX - b.clientX) || 1);   // fingers apart -> zoom in
      const shift = -((a.clientX + b.clientX) / 2 - g.cx0) * perPx;
      setX(g.anchor + (g.xr[0] - g.anchor) * f + shift, g.anchor + (g.xr[1] - g.anchor) * f + shift);
      return;
    }
    if (e.touches.length !== 1) return;
    const t0 = e.touches[0], dx = t0.clientX - g.x0, dy = t0.clientY - g.y0;
    if (g.mode === "wait") {
      if (Math.abs(dx) < 8 && Math.abs(dy) < 8) return;
      g.mode = Math.abs(dx) > Math.abs(dy) ? "pan" : "scroll";
      g.moved = true;
    }
    if (g.mode === "pan") {
      e.preventDefault(); e.stopPropagation();
      hide();
      setX(g.xr[0] - dx * perPx, g.xr[1] - dx * perPx);
    }
  }, {passive: false, capture: true});
  wrap.addEventListener("touchend", e => {
    if (!g) return;
    if (e.touches.length === 1 && g.mode === "pinch") {          // one finger lifted: continue as a pan
      const t0 = e.touches[0];
      g = {mode: "pan", x0: t0.clientX, y0: t0.clientY, xr: curX(), moved: true};
      return;
    }
    if (e.touches.length) return;
    if (!g.moved) {
      const now = Date.now();
      if (now - lastTap < 300) {                                   // double-tap: show everything again
        Plotly.relayout(div, {"xaxis.autorange": true, "yaxis.autorange": true});
        hide(); lastTap = 0;
      } else lastTap = now;
    }
    g = null;
  }, {capture: true});
  // switching a line on/off in the legend: refit the y-axis to what is shown
  div.on("plotly_restyle", () => { const r = curX(); setX(r[0], r[1]); });
});
</script>
"""


def line_chart(df, title, height=450, pct=False, tickformat=None, ytitle=None, shade=None, theme="light",
               decimals=4, suffix="", dashed=("Signal off",), steps=()):
    """Render df (date index, one column per line) as an interactive chart.
    shade: list of (start, end) dates to shade in the background.
    dashed / steps: column names drawn as dashed lines / step lines."""
    theme = theme if theme in THEMES else "light"
    t, colors, fallback = THEMES[theme], COLORS[theme], FALLBACK[theme]
    data = {
        "title": title, "height": height, "pct": pct, "tickformat": tickformat or "", "ytitle": ytitle or "",
        "decimals": decimals, "suffix": suffix,
        "x": [d.strftime("%Y-%m-%d") for d in df.index],
        "series": [{"name": c, "color": colors.get(c, fallback[i % len(fallback)]),
                    "dash": "dash" if c in dashed else "solid", "shape": "hv" if c in steps else "linear",
                    "y": [None if np.isnan(v) else round(float(v), 6) for v in df[c].values]}
                   for i, c in enumerate(df.columns)],
        "shade": [[a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")] for a, b in (shade or [])],
        "font": t["font"], "grid": t["grid"], "shadeColor": t["shade"], "dotEdge": t["dot_edge"],
    }
    html = (TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__H__", str(height))
            .replace("__SPIKE__", t["spike"]).replace("__GRID2__", t["grid2"]).replace("__FONT__", t["font"])
            .replace("__BOXBG__", t["box_bg"]).replace("__BOXBORDER__", t["box_border"]))
    components.html(html, height=height + 10)
