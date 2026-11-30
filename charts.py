"""
charts.py - interactive line charts for the Streamlit app.

Plotly.js in an HTML component, so the hover behaviour can be customised:
  - mouse wheel zooms, drag pans (box zoom available in the toolbar), double-click resets
  - Shift + drag stretches the axes: right/left zooms time in/out, up/down zooms height in/out
  - while hovering: a dotted vertical line at the date, one dot per line in the line's colour,
    and a value box fixed at the bottom right of the plot area
  - everything disappears when the mouse leaves the chart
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
                 shade="rgba(250,250,250,0.06)", dot_edge="#0e1117"),
    "light": dict(font="#1B2A41", grid="rgba(27,42,65,0.10)", box_bg="rgba(250,249,245,0.97)",
                  box_border="rgba(27,42,65,0.22)", spike="rgba(27,42,65,0.55)",
                  shade="rgba(27,42,65,0.06)", dot_edge="#EFEDE6"),
}

TEMPLATE = r"""
<div id="wrap" style="position:relative;width:100%;height:__H__px;">
  <div id="ttl" style="display:none;font:600 15px 'Source Sans Pro',sans-serif;color:__FONT__;padding:2px 4px 0;line-height:1.3;"></div>
  <div id="chart" style="width:100%;height:__H__px;"></div>
  <div id="vline" style="position:absolute;display:none;pointer-events:none;border-left:1.5px dotted __SPIKE__;"></div>
  <div id="dots"></div>
  <div id="box" style="position:absolute;display:none;pointer-events:none;padding:8px 12px;border-radius:6px;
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
  const h = D.height - ttl.offsetHeight;
  layout.height = h;
  div.style.height = h + "px";
}
if (touch) layout.dragmode = false;
const config = {scrollZoom: !touch, displaylogo: false, responsive: true,
                modeBarButtonsToRemove: ["select2d", "lasso2d"]};
if (touch || narrow) config.displayModeBar = false;

const fmt = v => D.pct ? (v * 100).toFixed(2) + "%" : v.toFixed(D.decimals) + D.suffix;
const fmtDate = x => new Date(String(x).slice(0, 10) + "T00:00:00Z")
  .toLocaleDateString("en-US", {month: "short", day: "numeric", year: "numeric", timeZone: "UTC"});

function hide() {
  vline.style.display = "none";
  box.style.display = "none";
  dots.forEach(d => d.style.display = "none");
}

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
    const fl = div._fullLayout;
    box.style.right = (fl.width - (xa._offset + xa._length) + 10) + "px";
    box.style.bottom = (fl.height - (ya._offset + ya._length) + 10) + "px";
    box.style.display = "block";
  });
  div.on("plotly_unhover", hide);
  div.on("plotly_relayout", hide);
  document.getElementById("wrap").addEventListener("mouseleave", hide);
  // leaving the chart's frame (the chart lives in its own iframe): hide as well
  document.addEventListener("mouseout", e => { if (!e.relatedTarget) hide(); });
  document.documentElement.addEventListener("mouseleave", hide);
  window.addEventListener("blur", hide);
  document.addEventListener("touchstart", e => { if (!div.contains(e.target)) hide(); }, {passive: true});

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
            .replace("__SPIKE__", t["spike"]).replace("__FONT__", t["font"])
            .replace("__BOXBG__", t["box_bg"]).replace("__BOXBORDER__", t["box_border"]))
    components.html(html, height=height + 10)
