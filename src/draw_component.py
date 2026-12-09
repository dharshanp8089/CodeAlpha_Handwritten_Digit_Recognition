"""Custom bidirectional HTML5 drawing pad using Streamlit Components v2."""

from __future__ import annotations

import streamlit.components.v2 as components_v2

_HTML = """
<div class="pad-root">
  <div class="canvas-stage">
    <div class="canvas-frame">
      <canvas id="drawCanvas" width="300" height="300" aria-label="Handwritten digit drawing pad"></canvas>
      <div class="canvas-grid is-visible" id="gridOverlay" aria-hidden="true"></div>
    </div>
  </div>

  <div class="toolbar">
    <div class="stroke-group">
      <span class="label">Stroke</span>
      <button type="button" class="chip" data-stroke="13">Thin</button>
      <button type="button" class="chip is-active" data-stroke="19">Medium</button>
      <button type="button" class="chip" data-stroke="25">Thick</button>
    </div>
    <div class="action-group">
      <button type="button" class="btn-ghost is-pressed" id="gridBtn" aria-pressed="true">Grid</button>
      <button type="button" class="btn-ghost" id="undoBtn" disabled>Undo</button>
      <button type="button" class="btn-ghost" id="clearBtn">Clear</button>
    </div>
  </div>

  <div class="samples-row">
    <span class="label">Try sample</span>
    <div class="sample-pills" id="samplePills"></div>
  </div>
</div>
"""

_CSS = """
.pad-root {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: #141413;
  user-select: none;
}

.canvas-stage {
  display: flex;
  justify-content: center;
  padding: 14px;
  background: #fbfbfa;
  border: 1px solid #e4e4df;
  border-radius: 10px;
}

.canvas-frame {
  position: relative;
  width: 300px;
  height: 300px;
  max-width: 100%;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid #d0d0c8;
  background: #ffffff;
  box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.04);
}

#drawCanvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: crosshair;
  touch-action: none;
}

.canvas-grid {
  position: absolute;
  inset: 0;
  pointer-events: none;
  opacity: 0;
  background-image:
    linear-gradient(to right, rgba(20, 20, 19, 0.045) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(20, 20, 19, 0.045) 1px, transparent 1px),
    linear-gradient(to right, transparent calc(50% - 0.5px), rgba(29, 78, 216, 0.16) calc(50% - 0.5px), rgba(29, 78, 216, 0.16) calc(50% + 0.5px), transparent calc(50% + 0.5px)),
    linear-gradient(to bottom, transparent calc(50% - 0.5px), rgba(29, 78, 216, 0.16) calc(50% - 0.5px), rgba(29, 78, 216, 0.16) calc(50% + 0.5px), transparent calc(50% + 0.5px));
  background-size: calc(100% / 14) calc(100% / 14), calc(100% / 14) calc(100% / 14), 100% 100%, 100% 100%;
  transition: opacity 150ms ease;
}

.canvas-grid.is-visible {
  opacity: 1;
}

.toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
}

.stroke-group,
.action-group {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.label {
  font-size: 12px;
  font-weight: 500;
  color: #5c5c57;
  margin-right: 2px;
}

.chip,
.btn-ghost {
  appearance: none;
  border: 1px solid #e4e4df;
  background: #ffffff;
  color: #5c5c57;
  font-family: inherit;
  font-size: 12px;
  font-weight: 500;
  padding: 5px 10px;
  border-radius: 6px;
  cursor: pointer;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
}

.chip:hover,
.btn-ghost:hover:not(:disabled) {
  background: #f6f6f3;
  color: #141413;
}

.chip.is-active,
.btn-ghost.is-pressed {
  border-color: #141413;
  color: #141413;
  background: #f6f6f3;
  font-weight: 600;
}

.btn-ghost:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.samples-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px solid #e4e4df;
}

.sample-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.sample-pill {
  appearance: none;
  width: 27px;
  height: 27px;
  border: 1px solid #e4e4df;
  border-radius: 6px;
  background: #fbfbfa;
  color: #141413;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  transition: border-color 120ms ease, background-color 120ms ease, color 120ms ease;
}

.sample-pill:hover {
  border-color: #1d4ed8;
  background: #eff6ff;
  color: #1d4ed8;
}
"""

_JS = """
export default function(component) {
  const { parentElement, setStateValue } = component;
  const canvas = parentElement.querySelector("#drawCanvas");
  const ctx = canvas.getContext("2d");
  const gridOverlay = parentElement.querySelector("#gridOverlay");
  const gridBtn = parentElement.querySelector("#gridBtn");
  const undoBtn = parentElement.querySelector("#undoBtn");
  const clearBtn = parentElement.querySelector("#clearBtn");
  const strokeBtns = parentElement.querySelectorAll("[data-stroke]");
  const samplePills = parentElement.querySelector("#samplePills");

  let strokeWidth = 19;
  let isDrawing = false;
  let strokes = [];
  let currentStroke = null;
  let emitCounter = 0;

  function fillWhite() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  function redraw() {
    fillWhite();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#111110";

    for (const stroke of strokes) {
      if (!stroke.points.length) continue;
      ctx.lineWidth = stroke.width;
      ctx.beginPath();
      if (stroke.points.length === 1) {
        const p = stroke.points[0];
        ctx.arc(p.x, p.y, stroke.width / 2, 0, Math.PI * 2);
        ctx.fillStyle = "#111110";
        ctx.fill();
      } else {
        ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
        for (let i = 1; i < stroke.points.length - 1; i += 1) {
          const midX = (stroke.points[i].x + stroke.points[i + 1].x) / 2;
          const midY = (stroke.points[i].y + stroke.points[i + 1].y) / 2;
          ctx.quadraticCurveTo(stroke.points[i].x, stroke.points[i].y, midX, midY);
        }
        const last = stroke.points[stroke.points.length - 1];
        ctx.lineTo(last.x, last.y);
        ctx.stroke();
      }
    }
    undoBtn.disabled = strokes.length === 0;
  }

  function emitCanvas(sourceName) {
    emitCounter += 1;
    if (strokes.length === 0) {
      setStateValue("drawing", { imageData: null, source: sourceName, seq: emitCounter });
      return;
    }
    setStateValue("drawing", {
      imageData: canvas.toDataURL("image/png"),
      source: sourceName,
      seq: emitCounter,
    });
  }

  function getCoords(event) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  canvas.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    isDrawing = true;
    currentStroke = { width: strokeWidth, points: [getCoords(e)] };
    strokes.push(currentStroke);
    redraw();
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!isDrawing || !currentStroke) return;
    currentStroke.points.push(getCoords(e));
    redraw();
  });

  function finishStroke() {
    if (!isDrawing) return;
    isDrawing = false;
    currentStroke = null;
    emitCanvas("Draw Pad");
  }

  canvas.addEventListener("pointerup", finishStroke);
  canvas.addEventListener("pointercancel", finishStroke);

  strokeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      strokeWidth = Number(btn.dataset.stroke);
      strokeBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
  });

  gridBtn.addEventListener("click", () => {
    const visible = gridOverlay.classList.toggle("is-visible");
    gridBtn.classList.toggle("is-pressed", visible);
    gridBtn.setAttribute("aria-pressed", String(visible));
  });

  undoBtn.addEventListener("click", () => {
    if (!strokes.length) return;
    strokes.pop();
    redraw();
    emitCanvas("Draw Pad");
  });

  clearBtn.addEventListener("click", () => {
    strokes = [];
    redraw();
    emitCanvas("Clear");
  });

  const templates = {
    0: [[{x:150,y:60},{x:108,y:80},{x:94,y:150},{x:108,y:220},{x:150,y:240},{x:192,y:220},{x:206,y:150},{x:192,y:80},{x:150,y:60}]],
    1: [[{x:126,y:88},{x:154,y:60},{x:154,y:240}]],
    2: [[{x:102,y:92},{x:138,y:60},{x:184,y:70},{x:194,y:112},{x:146,y:175},{x:98,y:232},{x:202,y:232}]],
    3: [[{x:102,y:74},{x:155,y:60},{x:192,y:88},{x:174,y:132},{x:132,y:144},{x:178,y:156},{x:198,y:202},{x:155,y:236},{x:102,y:222}]],
    4: [[{x:170,y:60},{x:98,y:175},{x:202,y:175}], [{x:174,y:60},{x:174,y:240}]],
    5: [[{x:192,y:64},{x:112,y:64},{x:108,y:136},{x:160,y:134},{x:196,y:170},{x:182,y:222},{x:132,y:236},{x:102,y:218}]],
    6: [[{x:178,y:62},{x:126,y:98},{x:104,y:174},{x:118,y:226},{x:164,y:236},{x:196,y:198},{x:178,y:154},{x:126,y:158},{x:106,y:182}]],
    7: [[{x:98,y:66},{x:200,y:66},{x:134,y:238}]],
    8: [[{x:150,y:140},{x:110,y:108},{x:122,y:64},{x:178,y:64},{x:190,y:108},{x:150,y:140},{x:104,y:184},{x:114,y:232},{x:186,y:232},{x:196,y:184},{x:150,y:140}]],
    9: [[{x:188,y:116},{x:164,y:152},{x:118,y:148},{x:102,y:104},{x:126,y:62},{x:178,y:66},{x:196,y:116},{x:174,y:238}]],
  };

  for (let d = 0; d <= 9; d += 1) {
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = "sample-pill";
    pill.textContent = String(d);
    pill.title = "Draw sample " + d;
    pill.addEventListener("click", () => {
      strokes = (templates[d] || []).map((pts) => ({ width: 19, points: pts }));
      redraw();
      emitCanvas("Sample " + d);
    });
    samplePills.appendChild(pill);
  }

  fillWhite();
}
"""

_draw_pad_component = components_v2.component(
    "numeral_draw_pad",
    html=_HTML,
    css=_CSS,
    js=_JS,
    isolate_styles=True,
)


def render_draw_pad(key: str = "draw_pad"):
    """Mount the interactive digit drawing pad and return its current state."""
    return _draw_pad_component(key=key, on_drawing_change=lambda: None)
