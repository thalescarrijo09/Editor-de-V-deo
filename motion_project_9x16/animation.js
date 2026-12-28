/**
 * Sinal e Prazo — Móveis Planejados (1080x1920 9:16 60fps Deterministic Motion Engine)
 * Driven frame-by-frame via window.renderFrame(frameIdx, fps).
 */

const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, t) => a + (b - a) * t;
const invLerp = (a, b, v) => clamp((v - a) / Math.max(1e-6, b - a));
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp(t), 3);
const easeInCubic = (t) => Math.pow(clamp(t), 3);
const easeInOutCubic = (t) => {
  const x = clamp(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};

// Damped spring (fast launch, subtle overshoot, crisp settle)
function springPop(t, dur = 0.45, zeta = 0.62, omega = 13.5) {
  if (t <= 0) return 0;
  if (t >= dur * 2.2) return 1;
  const tau = t / Math.max(0.05, dur);
  const w = omega * 0.42;
  const val = 1 - Math.exp(-zeta * w * tau) * (Math.cos(w * Math.sqrt(1 - zeta * zeta) * tau) + (zeta / Math.sqrt(1 - zeta * zeta)) * Math.sin(w * Math.sqrt(1 - zeta * zeta) * tau));
  return val;
}

function formatBRL(v) {
  const fixed = Math.max(0, v).toFixed(2);
  const [intPart, decPart] = fixed.split(".");
  const withDots = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  return `R$ ${withDots},${decPart}`;
}

function placeBox(el, box) {
  el.style.left = (box.x * 100).toFixed(4) + "%";
  el.style.top = (box.y * 100).toFixed(4) + "%";
  el.style.width = (box.w * 100).toFixed(4) + "%";
  el.style.height = (box.h * 100).toFixed(4) + "%";
}

function getScreenCenterOfNorm(containerEl, box) {
  const r = containerEl.getBoundingClientRect();
  return {
    x: r.left + r.width * box.cx,
    y: r.top + r.height * box.cy,
  };
}

function getScreenCenterOfEl(el) {
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width * 0.5, y: r.top + r.height * 0.5 };
}

function evalCursorTrack(t, keys) {
  if (!keys.length || t < keys[0].t || t > keys[keys.length - 1].t) {
    return { visible: false, x: 0, y: 0, tilt: 0, scale: 1 };
  }
  let idx = 0;
  for (let i = 0; i < keys.length - 1; i++) {
    if (t >= keys[i].t && t <= keys[i + 1].t) {
      idx = i;
      break;
    }
  }
  const a = keys[idx];
  const b = keys[idx + 1] || a;
  const u = invLerp(a.t, b.t, t);
  const e = easeInOutCubic(u);
  // Subtle quadratic Bezier arc
  const mx = (a.x + b.x) * 0.5 + (b.arcX || 0);
  const my = (a.y + b.y) * 0.5 + (b.arcY !== undefined ? b.arcY : -Math.min(55, Math.hypot(b.x - a.x, b.y - a.y) * 0.14));
  const om = 1 - e;
  const x = om * om * a.x + 2 * om * e * mx + e * e * b.x;
  const y = om * om * a.y + 2 * om * e * my + e * e * b.y;
  const vx = 2 * om * (mx - a.x) + 2 * e * (b.x - mx);
  const tilt = clamp(vx * 0.015, -14, 14);
  const fadeIn = invLerp(keys[0].t, keys[0].t + 0.16, t);
  const fadeOut = 1 - invLerp(keys[keys.length - 1].t - 0.16, keys[keys.length - 1].t, t);
  return { visible: true, x, y, tilt, opacity: Math.min(fadeIn, fadeOut) };
}

function renderRipples(t, clicks) {
  const rings = [document.getElementById("ripple-1"), document.getElementById("ripple-2"), document.getElementById("ripple-3")];
  rings.forEach((r) => { r.style.opacity = "0"; });
  for (const c of clicks) {
    const dt = t - c.t;
    if (dt >= 0 && dt <= 0.72) {
      const count = c.burst ? 3 : 2;
      for (let i = 0; i < count; i++) {
        const rd = dt - i * 0.09;
        if (rd >= 0 && rd <= 0.55) {
          const p = rd / 0.55;
          const sc = lerp(0.25, c.burst ? 2.4 + i * 0.55 : 1.75 + i * 0.35, easeOutCubic(p));
          const op = (1 - p) * (1 - p) * 0.92;
          const el = rings[i];
          el.style.left = c.x + "px";
          el.style.top = c.y + "px";
          el.style.borderColor = c.color || "#E87A48";
          el.style.transform = `scale(${sc.toFixed(3)})`;
          el.style.opacity = op.toFixed(3);
        }
      }
      break;
    }
  }
}

let C = null;
const $ = (id) => document.getElementById(id);

window.__initMotion = function (coords) {
  C = coords;

  // Scene 2 calibrated placements
  placeBox($("s2-hl-pill0"), C.s2.pill_vencido);
  placeBox($("s2-hl-pill1"), C.s2.pill_vencendo);
  placeBox($("s2-hl-pill2"), C.s2.pill_pagamentos);
  placeBox($("s2-hl-col0"), C.s2.col_orcamento);
  placeBox($("s2-hl-col1"), C.s2.col_medicao);
  placeBox($("s2-hl-col2"), C.s2.col_aprovado);
  placeBox($("s2-card-drag"), C.s2.card_clinica);

  // Scene 3 calibrated placements
  placeBox($("s3-hl-vencido"), C.s3.badge_vencido);
  placeBox($("s3-hl-restante"), C.s3.badge_restante);

  // Scene 4 calibrated KPI boxes + exact counter text boxes
  placeBox($("s4-hl-entrou"), C.s4.entrou_hoje);
  placeBox($("s4-hl-saiu"), C.s4.saiu_hoje);
  placeBox($("s4-hl-saldo"), C.s4.saldo_hoje);
  placeBox($("s4-hl-receber"), C.s4.a_receber);

  const kpiValMap = [
    ["kpi-entrou", C.s4.entrou_hoje_val],
    ["kpi-saiu", C.s4.saiu_hoje_val],
    ["kpi-saldo", C.s4.saldo_hoje_val],
    ["kpi-receber", C.s4.a_receber_val],
    ["kpi-rec-mes", C.s4.recebido_mes_val],
    ["kpi-custos-mes", C.s4.custos_mes_val],
    ["kpi-lucro-mes", C.s4.lucro_mes_val],
  ];
  for (const [id, b] of kpiValMap) {
    const el = $(id);
    // Slightly widen width so rolling digits never clip
    el.style.left = (b.x * 100).toFixed(4) + "%";
    el.style.top = ((b.y - 0.003) * 100).toFixed(4) + "%";
    el.style.width = ((b.w + 0.045) * 100).toFixed(4) + "%";
    el.style.height = ((b.h + 0.006) * 100).toFixed(4) + "%";
    el.style.fontSize = "26.5px";
  }

  // Scene 5A & 5B calibrated placements
  placeBox($("s5a-hl-carlos"), C.s5a.card_carlos);
  placeBox($("s5a-hl-clinica"), C.s5a.card_clinica);
  placeBox($("s5b-hl-logo"), C.s5b.logo_box);
  placeBox($("s5b-hl-paleta"), C.s5b.paleta_padrao);
  placeBox($("s5b-hl-salvar"), C.s5b.btn_salvar_paleta);

  // Prep SVG strokes for draw-in animations
  const swoosh = $("s3-swoosh-path");
  const swLen = swoosh.getTotalLength();
  swoosh.style.strokeDasharray = swLen;
  swoosh.style.strokeDashoffset = swLen;
  swoosh.dataset.len = swLen;

  const strike = $("s6-strike-path");
  const stLen = strike.getTotalLength();
  strike.style.strokeDasharray = stLen;
  strike.style.strokeDashoffset = stLen;
  strike.dataset.len = stLen;
};

function styleHighlight(el, activeAmount, color, glowRgba) {
  el.style.opacity = activeAmount.toFixed(3);
  if (activeAmount > 0.01) {
    el.style.border = `3.5px solid ${color}`;
    el.style.boxShadow = `0 0 24px ${glowRgba}, inset 0 0 12px ${glowRgba}`;
  }
}

function animateCaption(el, t, tIn, tOut, tiltDeg = -1.8) {
  if (t < tIn || t > tOut) {
    el.style.opacity = "0";
    return;
  }
  const sp = springPop(t - tIn, 0.34);
  const outP = invLerp(tOut - 0.22, tOut, t);
  const op = clamp((t - tIn) / 0.14) * (1 - easeInCubic(outP));
  const sc = lerp(0.76, 1.0, sp) * lerp(1.0, 0.88, easeInCubic(outP));
  const dy = lerp(34, 0, sp) + lerp(0, 22, easeInCubic(outP));
  const wob = Math.sin((t - tIn) * 3.0) * 0.65;
  el.style.opacity = op.toFixed(3);
  el.style.transform = `translateY(${dy.toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${(tiltDeg + wob).toFixed(2)}deg)`;
}

window.renderFrame = function (frameIdx, fps) {
  const t = frameIdx / fps;

  // Drift dotted canvas gently at all times
  $("bg-dots").style.transform = `translate(${((t * 14) % 38).toFixed(2)}px, ${((t * 10) % 38).toFixed(2)}px)`;
  $("s6-dots").style.transform = `translate(${((-t * 12) % 40).toFixed(2)}px, ${((t * 9) % 40).toFixed(2)}px)`;

  // Scene cut boundaries synced to Whisper + source cuts:
  // S1: 0.00 - 10.25 | S2: 10.25 - 20.65 | S3: 20.65 - 27.90 | S4: 27.90 - 35.75 | S5: 35.75 - 43.25 | S6: 43.25 - 53.75
  const activeScene =
    t < 10.25 ? 1 :
    t < 20.65 ? 2 :
    t < 27.90 ? 3 :
    t < 35.75 ? 4 :
    t < 43.25 ? 5 : 6;

  for (let i = 1; i <= 6; i++) {
    $(`scene-${i}`).style.display = i === activeScene ? "block" : "none";
  }

  // Default hide radial wipe & cursor
  $("radial-wipe").style.transform = "scale(0)";
  $("radial-wipe").style.opacity = "0";
  const cursorEl = $("svg-cursor");
  cursorEl.style.opacity = "0";
  let cursorState = { visible: false };
  let activeClicks = [];
  let cursorPress = 1.0;

  // ==================== SCENE 1 (0.00 -> 10.25s) ====================
  if (activeScene === 1) {
    const logoP = springPop(t - 0.08, 0.52);
    const logoBreath = 1 + Math.sin(t * 3.1) * 0.025;
    const whipP = easeInCubic(invLerp(9.78, 10.25, t));

    $("s1-wrap").style.transform = `scale(${lerp(1.0, 2.35, whipP).toFixed(4)})`;
    $("s1-wrap").style.opacity = (1 - whipP).toFixed(3);

    $("s1-logo").style.opacity = clamp(t / 0.20).toFixed(3);
    $("s1-logo").style.transform = `scale(${(lerp(0.35, 1.0, logoP) * logoBreath).toFixed(4)}) rotate(${(Math.sin(t * 2.2) * 2.2).toFixed(2)}deg)`;

    const titleP = springPop(t - 0.30, 0.45);
    $("s1-title").style.opacity = clamp((t - 0.30) / 0.22).toFixed(3);
    $("s1-title").style.transform = `translateY(${lerp(36, 0, titleP).toFixed(1)}px) scale(${lerp(0.88, 1, titleP).toFixed(4)})`;

    const subP = springPop(t - 0.55, 0.45);
    $("s1-sub1").style.opacity = clamp((t - 0.55) / 0.22).toFixed(3);
    $("s1-sub1").style.transform = `translateY(${lerp(28, 0, subP).toFixed(1)}px)`;

    const sub2P = springPop(t - 0.72, 0.48);
    $("s1-sub2").style.opacity = clamp((t - 0.72) / 0.22).toFixed(3);
    $("s1-sub2").style.transform = `translateY(${lerp(32, 0, sub2P).toFixed(1)}px) scale(${lerp(0.84, 1, sub2P).toFixed(4)})`;

    const sub3P = springPop(t - 1.05, 0.42);
    $("s1-sub3").style.opacity = clamp((t - 1.05) / 0.22).toFixed(3);
    $("s1-sub3").style.transform = `translateY(${lerp(20, 0, sub3P).toFixed(1)}px)`;

    // 3 chaos cards synced to: 2.32s ("orçamento no WhatsApp"), 4.18s ("sinal no PIX"), 5.24s ("medição no caderno")
    const cardCfg = [
      { id: "s1-c1", tIn: 2.28, baseRot: -1.9, fromX: -90, magY: 110 },
      { id: "s1-c2", tIn: 4.12, baseRot: 1.7, fromX: 90, magY: 0 },
      { id: "s1-c3", tIn: 5.20, baseRot: -1.4, fromX: -90, magY: -110 },
    ];
    const magP = easeInCubic(invLerp(9.62, 10.12, t));
    for (const c of cardCfg) {
      const el = $(c.id);
      const sp = springPop(t - c.tIn, 0.44);
      const op = clamp((t - c.tIn) / 0.16);
      const wob = Math.sin((t - c.tIn) * 2.8 + c.baseRot) * 1.1;
      const x = lerp(c.fromX, 0, sp);
      const y = lerp(42, 0, sp) + magP * c.magY;
      const sc = lerp(0.75, 1.0, sp) * lerp(1.0, 0.4, magP);
      el.style.opacity = (op * (1 - magP)).toFixed(3);
      el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${(c.baseRot + wob).toFixed(2)}deg)`;
    }

    // Punchline pill synced to 7.24s ("restante enorme para receber na entrega")
    const pillP = springPop(t - 7.18, 0.48);
    const pillPulse = 1 + Math.sin(Math.max(0, t - 7.5) * 5.2) * 0.025;
    $("s1-pill").style.opacity = (clamp((t - 7.18) / 0.16) * (1 - magP)).toFixed(3);
    $("s1-pill").style.transform = `translateY(${lerp(56, 0, pillP).toFixed(1)}px) scale(${(lerp(0.65, 1, pillP) * pillPulse).toFixed(4)}) rotate(${(-1.6 + Math.sin(t * 2.6) * 0.7).toFixed(2)}deg)`;
  }

  // ==================== SCENE 2 (10.25 -> 20.65s) ====================
  if (activeScene === 2) {
    const dt = t - 10.25;
    const enterP = springPop(dt, 0.56);
    const outZoom = easeInOutCubic(invLerp(20.18, 20.65, t));

    // Top eyebrow & heading
    const hdP = springPop(dt - 0.08, 0.44);
    $("s2-header").style.opacity = (clamp(dt / 0.22) * (1 - outZoom)).toFixed(3);
    $("s2-header").style.transform = `translateY(${lerp(-40, 0, hdP).toFixed(1)}px)`;

    // 2.5D browser gentle isometric settle + continuous breathing drift + rack-zoom exit into Medição
    const rx = lerp(14, 1.8, enterP) + Math.sin(dt * 0.9) * 1.1;
    const ry = lerp(-13, 0.5, enterP) + Math.cos(dt * 0.75) * 1.8;
    const sc = lerp(0.80, 1.0, enterP) * lerp(1.0, 1.38, outZoom);
    const tx = lerp(0, -18, outZoom);
    const ty = lerp(70, 0, enterP) + Math.sin(dt * 1.1) * 5 + lerp(0, -40, outZoom);
    $("s2-browser").style.opacity = clamp(dt / 0.20).toFixed(3);
    $("s2-browser").style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

    // Highlights on alert pills (11.15, 12.00, 12.80) and Kanban columns (15.20, 16.26, 17.24)
    const pill0 = invLerp(10.95, 11.18, t) * (1 - invLerp(11.75, 12.00, t));
    const pill1 = invLerp(11.80, 12.02, t) * (1 - invLerp(12.58, 12.82, t));
    const pill2 = invLerp(12.62, 12.84, t) * (1 - invLerp(13.38, 13.60, t));
    styleHighlight($("s2-hl-pill0"), pill0, "#DC2626", "rgba(220,38,38,0.30)");
    styleHighlight($("s2-hl-pill1"), pill1, "#F59E0B", "rgba(245,158,11,0.34)");
    styleHighlight($("s2-hl-pill2"), pill2, "#114B52", "rgba(17,75,82,0.28)");

    const col0 = invLerp(15.12, 15.32, t) * (1 - invLerp(16.10, 16.30, t));
    const col1 = invLerp(16.18, 16.38, t) * (1 - invLerp(17.10, 17.30, t));
    const col2 = invLerp(17.16, 17.36, t) * (1 - invLerp(18.45, 18.70, t));
    styleHighlight($("s2-hl-col0"), col0, "#114B52", "rgba(17,75,82,0.26)");
    styleHighlight($("s2-hl-col1"), col1, "#E87A48", "rgba(232,122,72,0.32)");
    styleHighlight($("s2-hl-col2"), col2, "#114B52", "rgba(17,75,82,0.26)");

    // Live lift & drag of isolated card_clinica_sorriso.png (13.65 -> 15.05s)
    const liftIn = easeOutCubic(invLerp(13.68, 13.92, t));
    const dragOut = easeInOutCubic(invLerp(13.90, 14.52, t));
    const dragBack = easeInOutCubic(invLerp(14.58, 15.02, t));
    const liftOut = easeInCubic(invLerp(14.88, 15.08, t));
    const liftAmt = clamp(liftIn - liftOut);
    const dragFrac = clamp(dragOut - dragBack);
    const dxCard = dragFrac * 185;
    const dyCard = -liftAmt * 18 - dragFrac * 12;
    const rotCard = -liftAmt * 2.5 + dragFrac * 3.8;
    const scCard = 1 + liftAmt * 0.065;
    const cardEl = $("s2-card-drag");
    cardEl.style.transform = `translate(${dxCard.toFixed(1)}px, ${dyCard.toFixed(1)}px) scale(${scCard.toFixed(4)}) rotate(${rotCard.toFixed(2)}deg)`;
    cardEl.style.boxShadow = liftAmt > 0.02
      ? `0 ${(18 * liftAmt).toFixed(1)}px ${(38 * liftAmt).toFixed(1)}px rgba(17, 45, 50, ${(0.34 * liftAmt).toFixed(3)})`
      : "none";

    // 5 Stage Chips synced to: orçamento (15.20), medição (16.26), projeto aprovado (17.24), produção (18.56), instalação (19.40)
    const stageTimes = [15.18, 16.22, 17.20, 18.50, 19.35];
    const stagesVis = invLerp(15.05, 15.30, t) * (1 - outZoom);
    $("s2-stages-wrap").style.opacity = stagesVis.toFixed(3);
    for (let i = 0; i < 5; i++) {
      const el = $(`stg-${i}`);
      const isLit = t >= stageTimes[i];
      el.classList.toggle("active", isLit);
      const sp = springPop(t - stageTimes[i], 0.30);
      const baseSp = springPop(t - (15.08 + i * 0.06), 0.36);
      const scChip = lerp(0.75, 1.0, baseSp) * (isLit ? lerp(1.12, 1.02, clamp((t - stageTimes[i]) / 0.35)) : 1.0);
      el.style.transform = `scale(${scChip.toFixed(4)})`;
    }

    // Playful kinetic captions
    animateCaption($("s2-cap1"), t, 10.55, 15.05, -1.6);
    animateCaption($("s2-cap2"), t, 15.12, 20.52, 1.4);

    // Live cursor targets computed from actual DOM rects
    const vp = $("s2-vp");
    const p0 = getScreenCenterOfNorm(vp, C.s2.pill_vencido);
    const p1 = getScreenCenterOfNorm(vp, C.s2.pill_vencendo);
    const p2 = getScreenCenterOfNorm(vp, C.s2.pill_pagamentos);
    const cardBase = getScreenCenterOfNorm(vp, C.s2.card_clinica);
    const cardDragged = { x: cardBase.x + 178, y: cardBase.y - 24 };
    const c0 = getScreenCenterOfNorm(vp, C.s2.col_orcamento);
    const c1 = getScreenCenterOfNorm(vp, C.s2.col_medicao);
    const c2 = getScreenCenterOfNorm(vp, C.s2.col_aprovado);
    const stg3 = getScreenCenterOfEl($("stg-3"));
    const stg4 = getScreenCenterOfEl($("stg-4"));

    cursorState = evalCursorTrack(t, [
      { t: 10.65, x: 960, y: 1080 },
      { t: 11.15, x: p0.x, y: p0.y },
      { t: 11.65, x: p0.x, y: p0.y },
      { t: 12.02, x: p1.x, y: p1.y },
      { t: 12.48, x: p1.x, y: p1.y },
      { t: 12.84, x: p2.x, y: p2.y },
      { t: 13.28, x: p2.x, y: p2.y },
      { t: 13.68, x: cardBase.x + 15, y: cardBase.y + 8 },
      { t: 13.90, x: cardBase.x + 15, y: cardBase.y + 4 },
      { t: 14.52, x: cardDragged.x + 15, y: cardDragged.y + 4, arcY: -18 },
      { t: 14.58, x: cardDragged.x + 15, y: cardDragged.y + 4 },
      { t: 15.02, x: cardBase.x + 15, y: cardBase.y + 8, arcY: -12 },
      { t: 15.32, x: c0.x, y: c0.y },
      { t: 16.05, x: c0.x, y: c0.y },
      { t: 16.38, x: c1.x, y: c1.y },
      { t: 17.05, x: c1.x, y: c1.y },
      { t: 17.38, x: c2.x, y: c2.y },
      { t: 18.25, x: c2.x, y: c2.y },
      { t: 18.62, x: stg3.x, y: stg3.y },
      { t: 19.20, x: stg3.x, y: stg3.y },
      { t: 19.50, x: stg4.x, y: stg4.y },
      { t: 20.30, x: stg4.x, y: stg4.y },
    ]);
    if (t >= 13.68 && t <= 14.95) cursorPress = 0.85;
    activeClicks.push({ t: 13.68, x: cardBase.x + 15, y: cardBase.y + 8, color: "#E87A48" });
  }

  // ==================== SCENE 3 (20.65 -> 27.90s) ====================
  if (activeScene === 3) {
    const dt = t - 20.65;
    const enterP = springPop(dt, 0.50);
    const outP = easeInCubic(invLerp(27.48, 27.90, t));

    // Brief 2-oscillation alert micro-shake when cursor locks onto "Vencido há 1 dia" (21.55 -> 22.15s)
    const shakeWin = invLerp(21.55, 22.15, t);
    const shakeAmt = shakeWin > 0 && shakeWin < 1 ? Math.sin(shakeWin * Math.PI * 4) * (1 - shakeWin) * 11 : 0;

    const rx = lerp(8, 2.0, enterP) + Math.sin(dt * 1.0) * 1.0;
    const ry = lerp(12, -1.8, enterP) + Math.cos(dt * 0.8) * 1.4;
    const sc = lerp(0.84, 1.02, enterP) * lerp(1.0, 0.88, outP);
    const tx = shakeAmt + lerp(0, -140, outP);
    const ty = lerp(55, 0, enterP) + Math.sin(dt * 1.2) * 5;

    const cardFrame = $("s3-card-frame");
    cardFrame.style.opacity = (clamp(dt / 0.18) * (1 - outP)).toFixed(3);
    cardFrame.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

    // Crimson pulse on "Vencido há 1 dia" (21.35 -> 24.30s)
    const redAmt = invLerp(21.30, 21.60, t) * (1 - invLerp(24.00, 24.35, t));
    const redPulse = 0.72 + 0.28 * Math.sin(t * 9.0);
    styleHighlight($("s3-hl-vencido"), redAmt * redPulse, "#DC2626", "rgba(220,38,38,0.48)");

    // Amber glow + animated sparkle on "Restante R$ 4.800,00" (24.15 -> 27.55s)
    const ambAmt = invLerp(24.10, 24.42, t) * (1 - outP);
    const ambPulse = 0.78 + 0.22 * Math.sin(t * 7.5);
    styleHighlight($("s3-hl-restante"), ambAmt * ambPulse, "#F59E0B", "rgba(245,158,11,0.46)");

    const spk = $("s3-sparkle");
    if (ambAmt > 0.05) {
      const bR = C.s3.badge_restante;
      spk.style.left = ((bR.x + bR.w - 0.015) * 100).toFixed(3) + "%";
      spk.style.top = ((bR.y - 0.025) * 100).toFixed(3) + "%";
      spk.style.opacity = ambAmt.toFixed(3);
      spk.style.transform = `scale(${(0.75 + 0.35 * Math.abs(Math.sin(t * 6.0))).toFixed(3)}) rotate(${(t * 90).toFixed(1)}deg)`;
    } else {
      spk.style.opacity = "0";
    }

    // Playful kinetic captions
    animateCaption($("s3-cap1"), t, 20.80, 27.60, -1.5);
    animateCaption($("s3-cap2"), t, 23.95, 27.65, 1.2);
    animateCaption($("s3-cap3"), t, 25.58, 27.72, -1.1);

    // Hand-drawn coral SVG underline swoosh under "pelo sistema..."
    const sw = $("s3-swoosh-path");
    const swLen = parseFloat(sw.dataset.len || "260");
    const swP = easeOutCubic(invLerp(24.45, 25.15, t));
    sw.style.strokeDashoffset = (swLen * (1 - swP)).toFixed(2);

    // Cursor targets
    const vp = $("s3-vp");
    const bVenc = getScreenCenterOfNorm(vp, C.s3.badge_vencido);
    const bRest = getScreenCenterOfNorm(vp, C.s3.badge_restante);
    cursorState = evalCursorTrack(t, [
      { t: 20.90, x: 940, y: 1120 },
      { t: 21.55, x: bVenc.x + 12, y: bVenc.y + 4 },
      { t: 23.85, x: bVenc.x + 12, y: bVenc.y + 4 },
      { t: 24.30, x: bRest.x + 18, y: bRest.y + 4, arcY: 16 },
      { t: 27.55, x: bRest.x + 18, y: bRest.y + 4 },
    ]);
    activeClicks.push({ t: 21.55, x: bVenc.x + 12, y: bVenc.y + 4, color: "#DC2626" });
    activeClicks.push({ t: 24.30, x: bRest.x + 18, y: bRest.y + 4, color: "#F59E0B" });
  }

  // ==================== SCENE 4 (27.90 -> 35.75s) ====================
  if (activeScene === 4) {
    const dt = t - 27.90;
    const enterP = springPop(dt, 0.52);
    const outP = easeInCubic(invLerp(35.32, 35.75, t));

    const hdP = springPop(dt - 0.06, 0.42);
    $("s4-header").style.opacity = (clamp(dt / 0.20) * (1 - outP)).toFixed(3);
    $("s4-header").style.transform = `translateY(${lerp(-36, 0, hdP).toFixed(1)}px)`;

    const rx = lerp(10, 1.5, enterP) + Math.sin(dt * 0.95) * 1.1;
    const ry = lerp(14, -0.8, enterP) + Math.cos(dt * 0.8) * 1.6;
    const tx = lerp(180, 0, enterP) + lerp(0, -160, outP);
    const ty = lerp(24, 0, enterP) + Math.sin(dt * 1.1) * 5;
    const sc = lerp(0.88, 1.0, enterP) * lerp(1.0, 0.90, outP);

    $("s4-browser").style.opacity = (clamp(dt / 0.18) * (1 - outP)).toFixed(3);
    $("s4-browser").style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

    // Pixel-calibrated rolling BRL counters synced to narration:
    // 29.38s "quanto entrou de sinal" | 31.14s "quanto saiu de material" | 33.10s "quanto ainda tem para receber"
    const counters = [
      { id: "kpi-entrou", t0: 29.25, dur: 1.05, target: 46475 },
      { id: "kpi-rec-mes", t0: 29.40, dur: 1.05, target: 46475 },
      { id: "kpi-saiu", t0: 31.05, dur: 0.95, target: 16200 },
      { id: "kpi-custos-mes", t0: 31.20, dur: 0.95, target: 16200 },
      { id: "kpi-saldo", t0: 31.95, dur: 0.90, target: 30275 },
      { id: "kpi-lucro-mes", t0: 32.10, dur: 0.90, target: 30275 },
      { id: "kpi-receber", t0: 33.05, dur: 1.05, target: 25175 },
    ];
    for (const c of counters) {
      const el = $(c.id);
      if (t < c.t0) {
        el.style.opacity = "1";
        el.textContent = "R$ 0,00";
        el.style.transform = "scale(1)";
      } else {
        const p = easeOutCubic(invLerp(c.t0, c.t0 + c.dur, t));
        el.style.opacity = "1";
        el.textContent = formatBRL(c.target * p);
        const pop = p < 1 ? 1 + Math.sin(p * Math.PI) * 0.07 : 1;
        el.style.transform = `scale(${pop.toFixed(4)})`;
      }
    }

    // Active card glows
    const hlEntrou = invLerp(29.20, 29.45, t) * (1 - invLerp(30.85, 31.10, t));
    const hlSaiu = invLerp(31.00, 31.25, t) * (1 - invLerp(32.00, 32.25, t));
    const hlSaldo = invLerp(32.05, 32.30, t) * (1 - invLerp(33.00, 33.25, t));
    const hlReceber = invLerp(33.05, 33.32, t) * (1 - outP);
    styleHighlight($("s4-hl-entrou"), hlEntrou, "#15803D", "rgba(21,128,61,0.34)");
    styleHighlight($("s4-hl-saiu"), hlSaiu, "#DC2626", "rgba(220,38,38,0.32)");
    styleHighlight($("s4-hl-saldo"), hlSaldo, "#1D4ED8", "rgba(29,78,216,0.32)");
    styleHighlight($("s4-hl-receber"), hlReceber, "#2563EB", "rgba(37,99,235,0.40)");

    animateCaption($("s4-cap1"), t, 28.15, 32.85, -1.4);
    animateCaption($("s4-cap2"), t, 32.92, 35.60, 1.5);

    const vp = $("s4-vp");
    const kE = getScreenCenterOfNorm(vp, C.s4.entrou_hoje);
    const kS = getScreenCenterOfNorm(vp, C.s4.saiu_hoje);
    const kSal = getScreenCenterOfNorm(vp, C.s4.saldo_hoje);
    const kR = getScreenCenterOfNorm(vp, C.s4.a_receber);

    cursorState = evalCursorTrack(t, [
      { t: 28.55, x: 940, y: 1180 },
      { t: 29.45, x: kE.x + 28, y: kE.y + 12 },
      { t: 30.80, x: kE.x + 28, y: kE.y + 12 },
      { t: 31.25, x: kS.x + 28, y: kS.y + 12 },
      { t: 31.95, x: kS.x + 28, y: kS.y + 12 },
      { t: 32.32, x: kSal.x + 24, y: kSal.y + 12 },
      { t: 32.95, x: kSal.x + 24, y: kSal.y + 12 },
      { t: 33.42, x: kR.x + 36, y: kR.y + 12, arcY: 28 },
      { t: 35.35, x: kR.x + 36, y: kR.y + 12 },
    ]);
    if (t >= 34.05 && t <= 34.25) cursorPress = 0.84;
    activeClicks.push({ t: 34.10, x: kR.x + 36, y: kR.y + 12, color: "#2563EB" });
  }

  // ==================== SCENE 5 (35.75 -> 43.25s) ====================
  if (activeScene === 5) {
    const dt = t - 35.75;
    const enterP = springPop(dt, 0.50);
    // 3D card-flip exit into Scene 6 at 42.85 -> 43.25s
    const flipOut = easeInCubic(invLerp(42.82, 43.25, t));

    // Top 3 module pills synced to: 35.98 "Clientes", 36.88 "compras de MDF", 38.26 "estoque de ferragens"
    const mods = [
      { id: "mod-clientes", tIn: 35.92, active: t >= 35.92 && t < 36.85 },
      { id: "mod-mdf", tIn: 36.85, active: t >= 36.85 && t < 38.22 },
      { id: "mod-ferragens", tIn: 38.22, active: t >= 38.22 && t < 39.60 },
    ];
    $("s5-pills-row").style.opacity = (1 - flipOut).toFixed(3);
    for (const m of mods) {
      const el = $(m.id);
      const sp = springPop(t - m.tIn, 0.36);
      el.classList.toggle("active", m.active);
      el.style.opacity = clamp((t - m.tIn) / 0.15).toFixed(3);
      el.style.transform = `translateY(${lerp(-28, 0, sp).toFixed(1)}px) scale(${lerp(0.75, m.active ? 1.05 : 1.0, sp).toFixed(4)})`;
    }

    // Smooth vertical slide inside browser viewport at 39.48 -> 40.05s (Clientes -> Identidade da loja)
    const swapP = easeInOutCubic(invLerp(39.48, 40.05, t));
    $("s5-pane-clientes").style.transform = `translateY(${lerp(0, -760, swapP).toFixed(1)}px)`;
    $("s5-pane-clientes").style.opacity = (1 - swapP).toFixed(3);
    $("s5-pane-identidade").style.transform = `translateY(${lerp(760, 0, swapP).toFixed(1)}px)`;
    $("s5-pane-identidade").style.opacity = swapP.toFixed(3);
    $("s5-url").innerHTML = swapP < 0.5
      ? `<span class="url-lock"></span>app.sinaleprazo.com.br/clientes`
      : `<span class="url-lock"></span>app.sinaleprazo.com.br/minha-loja`;

    const rx = lerp(10, 1.8, enterP) + Math.sin(dt * 0.9) * 1.0;
    const ry = lerp(-12, 0.8, enterP) + Math.cos(dt * 0.8) * 1.5 + lerp(0, 88, flipOut);
    const sc = lerp(0.86, 1.0, enterP) * lerp(1.0, 0.82, flipOut);
    const ty = lerp(50, 0, enterP) + Math.sin(dt * 1.1) * 5;
    $("s5-browser").style.opacity = (clamp(dt / 0.18) * (1 - flipOut)).toFixed(3);
    $("s5-browser").style.transform = `translate3d(0, ${ty.toFixed(1)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

    // Highlights in 5A (Clientes)
    const hlCarlos = invLerp(36.30, 36.55, t) * (1 - invLerp(37.55, 37.80, t));
    const hlClin = invLerp(37.70, 37.95, t) * (1 - invLerp(39.25, 39.50, t));
    styleHighlight($("s5a-hl-carlos"), hlCarlos, "#114B52", "rgba(17,75,82,0.24)");
    styleHighlight($("s5a-hl-clinica"), hlClin, "#E87A48", "rgba(232,122,72,0.28)");

    // Highlights & Orbiting color swatches around blue "C" logo in 5B (40.50 -> 42.85s)
    const orbVis = invLerp(40.45, 40.78, t) * (1 - flipOut);
    const bLogo = C.s5b.logo_box;
    const vpW = 964;
    const vpH = 964 * (C.s5b.size[1] / C.s5b.size[0]);
    const lcx = bLogo.cx * vpW;
    const lcy = bLogo.cy * vpH;
    const rxO = 68, ryO = 68;
    for (let i = 0; i < 4; i++) {
      const dot = $(`orb-${i}`);
      const ang = (t - 40.45) * 3.1 + i * (Math.PI / 2);
      const ox = lcx + Math.cos(ang) * rxO - 11;
      const oy = lcy + Math.sin(ang) * ryO - 11;
      dot.style.left = ox.toFixed(1) + "px";
      dot.style.top = oy.toFixed(1) + "px";
      dot.style.opacity = orbVis.toFixed(3);
      dot.style.transform = `scale(${(0.85 + 0.25 * Math.sin(ang)).toFixed(3)})`;
    }
    styleHighlight($("s5b-hl-logo"), orbVis * (1 - invLerp(41.75, 42.00, t)), "#3B82F6", "rgba(59,130,246,0.38)");
    styleHighlight($("s5b-hl-paleta"), invLerp(41.55, 41.80, t) * (1 - invLerp(42.15, 42.35, t)), "#E87A48", "rgba(232,122,72,0.36)");
    styleHighlight($("s5b-hl-salvar"), invLerp(42.15, 42.32, t) * (1 - flipOut), "#114B52", "rgba(17,75,82,0.45)");

    animateCaption($("s5-cap1"), t, 36.10, 40.05, -1.5);
    animateCaption($("s5-cap2"), t, 40.15, 42.95, 1.3);

    // Radial petrol-teal wipe enters cleanly at 42.90 -> 43.25s
    if (t >= 42.88) {
      const wp = easeInOutCubic(invLerp(42.88, 43.25, t));
      $("radial-wipe").style.opacity = "1";
      $("radial-wipe").style.transform = `scale(${wp.toFixed(4)})`;
    }

    // Cursor tracking across 5A then 5B
    const pA = $("s5-pane-clientes");
    const pB = $("s5-pane-identidade");
    const cCarlos = getScreenCenterOfNorm(pA, C.s5a.card_carlos);
    const cClin = getScreenCenterOfNorm(pA, C.s5a.card_clinica);
    const cLogo = getScreenCenterOfNorm(pB, C.s5b.logo_box);
    const cPal = getScreenCenterOfNorm(pB, C.s5b.paleta_padrao);
    const cSav = getScreenCenterOfNorm(pB, C.s5b.btn_salvar_paleta);

    cursorState = evalCursorTrack(t, [
      { t: 36.05, x: 960, y: 1120 },
      { t: 36.55, x: cCarlos.x - 180, y: cCarlos.y },
      { t: 37.55, x: cCarlos.x - 180, y: cCarlos.y },
      { t: 37.98, x: cClin.x - 180, y: cClin.y },
      { t: 39.20, x: cClin.x - 180, y: cClin.y },
      { t: 40.70, x: cLogo.x + 12, y: cLogo.y + 8 },
      { t: 41.40, x: cLogo.x + 12, y: cLogo.y + 8 },
      { t: 41.80, x: cPal.x, y: cPal.y },
      { t: 42.26, x: cSav.x, y: cSav.y },
      { t: 42.85, x: cSav.x, y: cSav.y },
    ]);
    if (t >= 42.22 && t <= 42.42) cursorPress = 0.84;
    activeClicks.push({ t: 42.26, x: cSav.x, y: cSav.y, color: "#E87A48" });
  }

  // ==================== SCENE 6 (43.25 -> 53.75s) ====================
  if (activeScene === 6) {
    const dt = t - 43.25;
    // Fade radial wipe out cleanly over first 0.25s
    if (dt < 0.28) {
      const wpOut = 1 - easeOutCubic(dt / 0.28);
      $("radial-wipe").style.opacity = wpOut.toFixed(3);
      $("radial-wipe").style.transform = "scale(1)";
    }

    // 3D perspective flip-in of the closing stage
    const flipIn = easeOutCubic(invLerp(0.0, 0.42, dt));
    $("s6-wrap").style.transform = `perspective(1600px) rotateY(${lerp(-70, 0, flipIn).toFixed(2)}deg) scale(${lerp(0.88, 1.0, flipIn).toFixed(4)})`;

    // 1. Logo bounces in (43.35s)
    const lp = springPop(t - 43.35, 0.48);
    $("s6-logo").style.opacity = clamp((t - 43.35) / 0.16).toFixed(3);
    $("s6-logo").style.transform = `scale(${(lerp(0.4, 1.0, lp) * (1 + Math.sin(dt * 2.8) * 0.02)).toFixed(4)})`;

    // 2. Urgency pill "3 VAGAS DE LOJA FUNDADORA" (43.65s)
    const up = springPop(t - 43.65, 0.46);
    const urgPulse = 1 + Math.sin(Math.max(0, t - 44.0) * 5.2) * 0.028;
    $("s6-urgency").style.opacity = clamp((t - 43.65) / 0.16).toFixed(3);
    $("s6-urgency").style.transform = `translateY(${lerp(36, 0, up).toFixed(1)}px) scale(${(lerp(0.7, 1, up) * urgPulse).toFixed(4)})`;

    // 3. Pricing cards synced to "implantação de R$ 197" (45.95s) & "mensalidade de R$ 67" (49.02s)
    const c1p = springPop(t - 45.92, 0.48);
    $("s6-card1").style.opacity = clamp((t - 45.92) / 0.16).toFixed(3);
    $("s6-card1").style.transform = `translateX(${lerp(-80, 0, c1p).toFixed(1)}px) scale(${lerp(0.78, 1, c1p).toFixed(4)})`;

    const c2p = springPop(t - 48.95, 0.48);
    $("s6-card2").style.opacity = clamp((t - 48.95) / 0.16).toFixed(3);
    $("s6-card2").style.transform = `translateX(${lerp(80, 0, c2p).toFixed(1)}px) scale(${lerp(0.78, 1, c2p).toFixed(4)})`;

    // 4. Old price + animated diagonal coral SVG strikethrough (50.10s)
    const opP = clamp((t - 50.05) / 0.24);
    $("s6-old-price").style.opacity = opP.toFixed(3);
    const stPath = $("s6-strike-path");
    const stLen = parseFloat(stPath.dataset.len || "640");
    const stDraw = easeOutCubic(invLerp(50.32, 50.92, t));
    stPath.style.strokeDashoffset = (stLen * (1 - stDraw)).toFixed(2);

    // 5. Question line synced to 51.14s ("Quer ver em 15 minutos, sem compromisso?")
    const qp = springPop(t - 51.10, 0.44);
    $("s6-question").style.opacity = clamp((t - 51.10) / 0.18).toFixed(3);
    $("s6-question").style.transform = `translateY(${lerp(30, 0, qp).toFixed(1)}px)`;

    // 6. CTA button "sinaleprazo.com.br" (51.55s) + celebratory click rebound at 52.80s!
    const bp = springPop(t - 51.55, 0.46);
    const clickDt = t - 52.80;
    let btnBounce = 1.0;
    if (clickDt >= 0 && clickDt < 0.14) btnBounce = lerp(1.0, 0.91, clickDt / 0.14);
    else if (clickDt >= 0.14 && clickDt < 0.48) btnBounce = lerp(0.91, 1.07, springPop(clickDt - 0.14, 0.25));
    else if (clickDt >= 0.48) btnBounce = lerp(1.07, 1.02, clamp((clickDt - 0.48) / 0.3));
    const btnGlow = clickDt >= 0 ? "0 0 58px rgba(246, 197, 83, 0.85), 0 22px 54px rgba(232, 122, 72, 0.65), 0 0 0 5px rgba(255,255,255,0.45)"
      : "0 22px 54px rgba(232, 122, 72, 0.54), 0 0 0 4px rgba(255,255,255,0.20)";

    const ctaBtn = $("s6-cta-btn");
    ctaBtn.style.opacity = clamp((t - 51.55) / 0.16).toFixed(3);
    ctaBtn.style.transform = `scale(${(lerp(0.68, 1.0, bp) * btnBounce).toFixed(4)})`;
    ctaBtn.style.boxShadow = btnGlow;

    // Animated cursor glides onto "sinaleprazo.com.br" and clicks at 52.80s!
    const btnPos = getScreenCenterOfEl(ctaBtn);
    cursorState = evalCursorTrack(t, [
      { t: 52.05, x: 960, y: 1840 },
      { t: 52.76, x: btnPos.x + 12, y: btnPos.y + 8, arcY: -65 },
      { t: 53.75, x: btnPos.x + 12, y: btnPos.y + 8 },
    ]);
    if (t >= 52.78 && t <= 52.96) cursorPress = 0.82;
    activeClicks.push({ t: 52.80, x: btnPos.x + 12, y: btnPos.y + 8, color: "#FAF6F0", burst: true });
  }

  // Render SVG cursor & concentric click ripples
  if (cursorState.visible) {
    cursorEl.style.opacity = (cursorState.opacity ?? 1).toFixed(3);
    cursorEl.style.transform = `translate3d(${(cursorState.x - 8).toFixed(1)}px, ${(cursorState.y - 6).toFixed(1)}px, 0) scale(${cursorPress.toFixed(3)}) rotate(${cursorState.tilt.toFixed(2)}deg)`;
  }
  renderRipples(t, activeClicks);
};
