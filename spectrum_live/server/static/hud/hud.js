// SPECTRUM HUD — reference head-up-display client for goggles.
//
// Consumes /ws/world (same feed as the operator dashboard). Renders each
// geolocated entity as an AR marker. Entities the wearer cannot directly see
// (e.g. behind a wall) are still shown — dashed "X-ray" style — because the
// drone detected them from above. THIS is the deliverable "see-through" effect:
// geolocated overlays, not literal wall penetration.
//
// Positioning here uses the entity's normalized image position from the drone
// view as a stand-in for head-pose-corrected placement. On a real headset you
// would replace `screenPos()` with a projection from the wearer's pose +
// the entity's lat/lon (range/bearing are already provided in the feed).

function screenPos(e, frame) {
  // Map drone-image bbox center -> HUD screen coords (preview behavior).
  const [fw, fh] = frame && frame.length === 2 ? frame : [1920, 1080];
  const cx = (e.bbox[0] + e.bbox[2]) / 2 / fw;
  const cy = (e.bbox[1] + e.bbox[3]) / 2 / fh;
  return { x: cx * window.innerWidth, y: cy * window.innerHeight };
}

// Heuristic: treat distant entities as "occluded / not in direct line of
// sight" so the X-ray styling demonstrates. Real systems use line-of-sight
// raycasts against a wall/occlusion map.
function isOccluded(e) {
  return (e.range_m != null && e.range_m > 8) || e.thermal_signature != null;
}

const overlays = document.getElementById("overlays");
const els = {};
const polyLayer = document.getElementById("poly-layer");
const polyEls = {};
const SVG_NS = "http://www.w3.org/2000/svg";

const STROKE = { low: "#1eff9b", medium: "#ffd11e", high: "#ff7a1e", critical: "#ff2e4d" };

function polyPoints(e, frame) {
  // Scale frame pixels -> window coords, same mapping as screenPos().
  const [fw, fh] = frame && frame.length === 2 ? frame : [1920, 1080];
  const sx = window.innerWidth / fw, sy = window.innerHeight / fh;
  return e.polygon.map(([x, y]) => `${x * sx},${y * sy}`).join(" ");
}

function renderPolys(entities, frame, seen) {
  const polySeen = new Set();
  for (const e of entities) {
    if (!e.polygon || e.polygon.length < 3) continue;
    polySeen.add(e.entity_id);
    let p = polyEls[e.entity_id];
    if (!p) {
      p = document.createElementNS(SVG_NS, "polygon");
      polyLayer.appendChild(p);
      polyEls[e.entity_id] = p;
    }
    const color = STROKE[e.threat_level] || STROKE.low;
    p.setAttribute("points", polyPoints(e, frame));
    p.setAttribute("stroke", color);
    p.setAttribute("fill", color);
    p.classList.toggle("occluded", isOccluded(e));
  }
  for (const id of Object.keys(polyEls)) {
    if (!polySeen.has(id)) { polyLayer.removeChild(polyEls[id]); delete polyEls[id]; }
  }
}

function renderCompass() {
  const ticks = document.getElementById("compass-ticks");
  if (ticks.childElementCount) return;
  const dirs = ["N", "30", "60", "E", "120", "150", "S", "210", "240", "W", "300", "330"];
  dirs.forEach((d, i) => {
    const t = document.createElement("div");
    t.className = "tick";
    t.style.left = (i / dirs.length * 100) + "%";
    t.textContent = d;
    ticks.appendChild(t);
  });
}

function render(data) {
  const frame = data.frame_size;
  const seen = new Set();
  for (const e of (data.entities || [])) {
    seen.add(e.entity_id);
    const pos = screenPos(e, frame);
    let el = els[e.entity_id];
    if (!el) {
      el = document.createElement("div");
      el.innerHTML = `<div class="box"></div>
        <div class="label"></div><div class="rng"></div>`;
      overlays.appendChild(el);
      els[e.entity_id] = el;
    }
    const occ = isOccluded(e);
    el.className = `marker ${e.threat_level}` +
      (e.is_person ? " person" : "") + (occ ? " occluded" : "");
    el.style.left = pos.x + "px";
    el.style.top = pos.y + "px";
    el.querySelector(".label").textContent =
      (e.is_person ? "◉ " : "") + e.class_name.toUpperCase() +
      (occ ? " ⟂WALL" : "");
    el.querySelector(".rng").textContent =
      (e.range_m != null ? e.range_m.toFixed(0) + "m " : "") +
      (e.bearing_deg != null ? e.bearing_deg.toFixed(0) + "°" : "");
  }
  for (const id of Object.keys(els)) {
    if (!seen.has(id)) { overlays.removeChild(els[id]); delete els[id]; }
  }
  renderPolys(data.entities || [], frame, seen);

  const s = data.stats || {};
  document.getElementById("hud-people").textContent = "PEOPLE " + (s.person_count ?? 0);
  document.getElementById("hud-threat").textContent = "THREAT " + (s.high_threat_count ?? 0);

  // Critical alerts at the bottom.
  const crit = (data.entities || []).filter(e => e.threat_level === "critical");
  const alerts = document.getElementById("hud-alerts");
  alerts.innerHTML = crit.slice(0, 3).map(e =>
    `<div class="alert">⚠ ${e.class_name.toUpperCase()} ${e.range_m != null ? e.range_m.toFixed(0)+'m' : ''}</div>`
  ).join("");
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/world`);
  const state = document.getElementById("hud-state");
  ws.onopen = () => { state.textContent = "LINK OK"; state.classList.add("ok"); };
  ws.onclose = () => { state.textContent = "LINK LOST"; state.classList.remove("ok");
    setTimeout(connect, 2000); };
  ws.onmessage = (ev) => render(JSON.parse(ev.data));
}

renderCompass();
connect();
