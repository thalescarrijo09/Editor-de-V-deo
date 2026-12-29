/**
 * Sinal e Prazo — Na Prática 1/6: Cadastrar um cliente (1080x1920 9:16 60fps)
 * Deterministic frame-by-frame motion engine synced to Whisper word timestamps.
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

function springPop(t, dur = 0.42, zeta = 0.62, omega = 13.5) {
  if (t <= 0) return 0;
  if (t >= dur * 2.2) return 1;
  const tau = t / Math.max(0.05, dur);
  const w = omega * 0.42;
  return 1 - Math.exp(-zeta * w * tau) * (
    Math.cos(w * Math.sqrt(1 - zeta * zeta) * tau) +
    (zeta / Math.sqrt(1 - zeta * zeta)) * Math.sin(w * Math.sqrt(1 - zeta * zeta) * tau)
  );
}

function placeBox(el, box, padX = 0, padY = 0) {
  el.style.left = ((box.x - padX) * 100).toFixed(4) + "%";
  el.style.top = ((box.y - padY) * 100).toFixed(4) + "%";
  el.style.width = ((box.w + padX * 2) * 100).toFixed(4) + "%";
  el.style.height = ((box.h + padY * 2) * 100).toFixed(4) + "%";
}

function getScreenCenterOfNorm(containerEl, box) {
  const r = containerEl.getBoundingClientRect();
  return {
    x: r.left + r.width * box.cx,
    y: r.top + r.height * box.cy,
  };
}

function evalCursorTrack(t, keys) {
  if (!keys.length || t < keys[0].t || t > keys[keys.length - 1].t) {
    return { visible: false, x: 0, y: 0, tilt: 0, opacity: 0 };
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
  const mx = (a.x + b.x) * 0.5 + (b.arcX || 0);
  const my = (a.y + b.y) * 0.5 + (b.arcY !== undefined ? b.arcY : -Math.min(48, Math.hypot(b.x - a.x, b.y - a.y) * 0.14));
  const om = 1 - e;
  const x = om * om * a.x + 2 * om * e * mx + e * e * b.x;
  const y = om * om * a.y + 2 * om * e * my + e * e * b.y;
  const vx = 2 * om * (mx - a.x) + 2 * e * (b.x - mx);
  const tilt = clamp(vx * 0.015, -14, 14);
  const fadeIn = invLerp(keys[0].t, keys[0].t + 0.14, t);
  const fadeOut = 1 - invLerp(keys[keys.length - 1].t - 0.14, keys[keys.length - 1].t, t);
  return { visible: true, x, y, tilt, opacity: Math.min(fadeIn, fadeOut) };
}

function renderRipples(t, clicks) {
  const rings = [document.getElementById("ripple-1"), document.getElementById("ripple-2"), document.getElementById("ripple-3")];
  rings.forEach((r) => { r.style.opacity = "0"; });
  for (const c of clicks) {
    const dt = t - c.t;
    if (dt >= 0 && dt <= 0.65) {
      const count = c.burst ? 3 : 2;
      for (let i = 0; i < count; i++) {
        const rd = dt - i * 0.08;
        if (rd >= 0 && rd <= 0.50) {
          const p = rd / 0.50;
          const sc = lerp(0.24, c.burst ? 2.2 + i * 0.45 : 1.65 + i * 0.3, easeOutCubic(p));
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

function styleHighlight(el, activeAmount, color, glowRgba) {
  el.style.opacity = activeAmount.toFixed(3);
  if (activeAmount > 0.01) {
    el.style.border = `3.5px solid ${color}`;
    el.style.boxShadow = `0 0 22px ${glowRgba}, inset 0 0 10px ${glowRgba}`;
  }
}

function animateHeadline(el, t, tIn, tOut) {
  if (t < tIn || t > tOut) {
    el.style.opacity = "0";
    return;
  }
  const sp = springPop(t - tIn, 0.34);
  const outP = invLerp(tOut - 0.18, tOut, t);
  const op = clamp((t - tIn) / 0.12) * (1 - easeInCubic(outP));
  const dy = lerp(26, 0, sp) + lerp(0, -24, easeInCubic(outP));
  const sc = lerp(0.88, 1.0, sp);
  el.style.opacity = op.toFixed(3);
  el.style.transform = `translateY(${dy.toFixed(1)}px) scale(${sc.toFixed(4)})`;
}

function animateCaption(el, t, tIn, tOut, tiltDeg = -1.4) {
  if (t < tIn || t > tOut) {
    el.style.opacity = "0";
    return;
  }
  const sp = springPop(t - tIn, 0.32);
  const outP = tOut < 7.90 ? invLerp(tOut - 0.18, tOut, t) : 0;
  const op = clamp((t - tIn) / 0.12) * (1 - easeInCubic(outP));
  const sc = lerp(0.76, 1.0, sp) * lerp(1.0, 0.88, easeInCubic(outP));
  const dy = lerp(34, 0, sp) + lerp(0, 22, easeInCubic(outP));
  const wob = Math.sin((t - tIn) * 3.2) * 0.55;
  el.style.opacity = op.toFixed(3);
  el.style.transform = `translateY(${dy.toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${(tiltDeg + wob).toFixed(2)}deg)`;
}

let C = null;
const $ = (id) => document.getElementById(id);

window.__initMotion = function (coords) {
  C = coords;

  // Act 1 calibrated highlights
  placeBox($("s1-hl-carlos"), C.s1.card_carlos);
  placeBox($("s1-hl-clinica"), C.s1.card_clinica);

  // Act 2 isolated modal exact position over ui_s1_clientes.png
  placeBox($("b1-modal-wrap"), C.s2.modal);
  // Live typing input fields inside modal (exact inset 2px inside gray border)
  placeBox($("field-nome"), C.modal_rel.input_nome, -0.002, -0.002);
  placeBox($("field-whats"), C.modal_rel.input_whatsapp, -0.002, -0.002);
  placeBox($("modal-hl-salvar"), C.modal_rel.btn_salvar, 0.004, 0.004);

  // Act 3 calibrated highlights
  placeBox($("s3-hl-clinica"), C.s3.card_clinica);
  placeBox($("s3-hl-hist1"), C.s3.btn_hist_clinica, 0.005, 0.006);
  placeBox($("s3-hl-hist2"), C.s3.btn_hist_dona_lucia, 0.005, 0.006);

  // Position Act 3 floating order-history callout cleanly in open right space of Clínica Sorriso card
  const hb = C.s3.btn_hist_clinica;
  $("s3-callout").style.left = "43.5%";
  $("s3-callout").style.top = ((hb.y - 0.012) * 100).toFixed(3) + "%";

  // Prep SVG underline swoosh
  const sw = $("cap3-swoosh");
  const swLen = sw.getTotalLength();
  sw.style.strokeDasharray = swLen;
  sw.style.strokeDashoffset = swLen;
  sw.dataset.len = swLen;
};

const NOME_STR = "Ana Paula Souza";
const WHATS_STR = "(64) 99812-4510";

window.renderFrame = function (frameIdx, fps) {
  const t = frameIdx / fps;

  // Gentle dotted background drift
  $("bg-dots").style.transform = `translate(${((t * 16) % 38).toFixed(2)}px, ${((t * 11) % 38).toFixed(2)}px)`;

  // Top badge & stopwatch pop
  const epSp = springPop(t - 0.04, 0.40);
  $("ep-badge").style.transform = `scale(${(lerp(0.65, 1.0, epSp) * (1 + Math.sin(t * 4.2) * 0.02)).toFixed(4)})`;

  const tmSp = springPop(t - 1.24, 0.36);
  $("timer-badge").style.opacity = clamp((t - 1.24) / 0.14).toFixed(3);
  $("timer-badge").style.transform = `scale(${lerp(0.6, 1.0, tmSp).toFixed(4)}) rotate(${(Math.sin(t * 5.0) * 2.0).toFixed(2)}deg)`;

  // Morphing top headlines synced to Whisper beats:
  // 0.00-2.70 "Cadastrar um cliente" | 2.70-4.72 "Nome e WhatsApp" | 4.72-7.97 "Pronto, está na lista"
  animateHeadline($("hl-1"), t, 0.06, 2.72);
  animateHeadline($("hl-2"), t, 2.70, 4.74);
  animateHeadline($("hl-3"), t, 4.72, 8.20);

  // Kinetic captions (safe zone y=1404)
  animateCaption($("cap-1"), t, 0.48, 2.68, -1.5);
  animateCaption($("cap-2"), t, 2.74, 4.68, 1.3);
  animateCaption($("cap-3"), t, 4.84, 8.20, -1.2);

  // Coral SVG underline swoosh under "histórico de pedidos" (6.30 -> 7.00s)
  const sw = $("cap3-swoosh");
  const swLen = parseFloat(sw.dataset.len || "360");
  const swP = easeOutCubic(invLerp(6.28, 6.95, t));
  sw.style.strokeDashoffset = (swLen * (1 - swP)).toFixed(2);

  // Footer gentle spring entrance
  const ftP = springPop(t - 0.20, 0.45);
  $("brand-footer").style.opacity = clamp((t - 0.20) / 0.22).toFixed(3);
  $("brand-footer").style.transform = `translateY(${lerp(24, 0, ftP).toFixed(1)}px)`;

  const isAct3 = t >= 4.72;
  const b1 = $("b1-frame");
  const b3 = $("b3-frame");
  const cursorEl = $("svg-cursor");
  let cursorState = { visible: false };
  let activeClicks = [];
  let cursorPress = 1.0;

  if (!isAct3) {
    // ==================== ACTS 1 & 2 (0.00 -> 4.72s) ====================
    b1.style.display = "block";
    b3.style.display = "none";

    const enterP = springPop(t - 0.06, 0.52);
    const modalP = springPop(t - 2.68, 0.40);
    const modalPush = easeInOutCubic(invLerp(2.65, 3.10, t));
    const exitZoom = easeInCubic(invLerp(4.42, 4.72, t));

    const rx = lerp(12, 1.6, enterP) + Math.sin(t * 1.1) * 1.0;
    const ry = lerp(-12, 0.4, enterP) + Math.cos(t * 0.9) * 1.4;
    const sc = lerp(0.84, 1.0, enterP) * lerp(1.0, 1.015, modalPush) * lerp(1.0, 1.18, exitZoom);
    const ty = lerp(52, 0, enterP) + Math.sin(t * 1.2) * 4;

    b1.style.opacity = (clamp(t / 0.16) * (1 - exitZoom)).toFixed(3);
    b1.style.transform = `translate3d(0, ${ty.toFixed(1)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

    // Act 1 row hovers (0.75 -> 2.45s)
    const hlC1 = invLerp(0.70, 0.92, t) * (1 - invLerp(1.55, 1.78, t));
    const hlC2 = invLerp(1.65, 1.88, t) * (1 - invLerp(2.45, 2.65, t));
    styleHighlight($("s1-hl-carlos"), hlC1, "#114B52", "rgba(17,75,82,0.24)");
    styleHighlight($("s1-hl-clinica"), hlC2, "#E87A48", "rgba(232,122,72,0.28)");

    // Act 2: Backdrop dim + Spring-open Modal (2.66 -> 4.72s)
    const dimP = easeOutCubic(invLerp(2.64, 2.86, t)) * (1 - easeInCubic(invLerp(4.36, 4.62, t)));
    $("b1-dim").style.opacity = dimP.toFixed(3);

    const modalOut = easeInCubic(invLerp(4.34, 4.60, t));
    const modalVis = clamp((t - 2.66) / 0.12) * (1 - modalOut);
    const modalSc = lerp(0.82, 1.12, modalP) * lerp(1.0, 0.86, modalOut);
    const modalWrap = $("b1-modal-wrap");
    modalWrap.style.opacity = modalVis.toFixed(3);
    modalWrap.style.transform = `scale(${modalSc.toFixed(4)})`;

    // Live typing in "Nome" field (2.82 -> 3.30s)
    const nomeFocus = t >= 2.80 && t < 3.34;
    const nomeTypedFrac = invLerp(2.84, 3.26, t);
    const nomeChars = t >= 2.82 ? Math.min(NOME_STR.length, Math.ceil(nomeTypedFrac * NOME_STR.length)) : 0;
    const fNome = $("field-nome");
    if (t >= 2.80) {
      fNome.style.opacity = "1";
      fNome.style.border = nomeFocus ? "2.2px solid #2563EB" : "1.5px solid #CBD5E1";
      fNome.style.boxShadow = nomeFocus ? "0 0 0 3px rgba(37,99,235,0.20)" : "none";
      $("txt-nome").textContent = NOME_STR.slice(0, nomeChars);
      $("caret-nome").style.display = nomeFocus && Math.floor(t * 7) % 2 === 0 ? "inline-block" : "none";
    } else {
      fNome.style.opacity = "0";
    }

    // Live typing in "WhatsApp" field (3.36 -> 3.96s)
    const whatsFocus = t >= 3.34 && t < 4.04;
    const whatsTypedFrac = invLerp(3.38, 3.94, t);
    const whatsChars = t >= 3.36 ? Math.min(WHATS_STR.length, Math.ceil(whatsTypedFrac * WHATS_STR.length)) : 0;
    const fWhats = $("field-whats");
    if (t >= 3.34) {
      fWhats.style.opacity = "1";
      fWhats.style.border = whatsFocus ? "2.2px solid #2563EB" : "1.5px solid #CBD5E1";
      fWhats.style.boxShadow = whatsFocus ? "0 0 0 3px rgba(37,99,235,0.20)" : "none";
      $("txt-whats").textContent = WHATS_STR.slice(0, whatsChars);
      $("caret-whats").style.display = whatsFocus && Math.floor(t * 7) % 2 === 0 ? "inline-block" : "none";
    } else {
      fWhats.style.opacity = "0";
    }

    // Highlight "Salvar cliente" button (4.02 -> 4.42s)
    const savGlow = invLerp(3.98, 4.12, t) * (1 - modalOut);
    const savClicked = t >= 4.12;
    styleHighlight(
      $("modal-hl-salvar"),
      savGlow,
      savClicked ? "#16A34A" : "#E87A48",
      savClicked ? "rgba(22,163,74,0.52)" : "rgba(232,122,72,0.45)"
    );

    // Calibrated cursor targets computed live from DOM rects
    const vp = $("b1-vp");
    const cCarlos = getScreenCenterOfNorm(vp, C.s1.card_carlos);
    const cClin = getScreenCenterOfNorm(vp, C.s1.card_clinica);
    const cNome = getScreenCenterOfNorm(modalWrap, C.modal_rel.input_nome);
    const cWhats = getScreenCenterOfNorm(modalWrap, C.modal_rel.input_whatsapp);
    const cSav = getScreenCenterOfNorm(modalWrap, C.modal_rel.btn_salvar);

    cursorState = evalCursorTrack(t, [
      { t: 0.45, x: 960, y: 1240 },
      { t: 0.92, x: cCarlos.x - 110, y: cCarlos.y },
      { t: 1.50, x: cCarlos.x - 110, y: cCarlos.y },
      { t: 1.88, x: cClin.x - 110, y: cClin.y },
      { t: 2.38, x: cClin.x - 110, y: cClin.y },
      { t: 2.80, x: cNome.x - 75, y: cNome.y + 2 },
      { t: 3.16, x: cNome.x - 75, y: cNome.y + 2 },
      { t: 3.36, x: cWhats.x - 75, y: cWhats.y + 2, arcY: 10 },
      { t: 3.84, x: cWhats.x - 75, y: cWhats.y + 2 },
      { t: 4.10, x: cSav.x + 6, y: cSav.y + 4, arcY: 20 },
      { t: 4.58, x: cSav.x + 6, y: cSav.y + 4 },
    ]);

    if ((t >= 2.78 && t <= 2.90) || (t >= 3.34 && t <= 3.46) || (t >= 4.10 && t <= 4.26)) {
      cursorPress = 0.83;
    }
    activeClicks.push({ t: 2.80, x: cNome.x - 75, y: cNome.y + 2, color: "#2563EB" });
    activeClicks.push({ t: 3.36, x: cWhats.x - 75, y: cWhats.y + 2, color: "#2563EB" });
    activeClicks.push({ t: 4.12, x: cSav.x + 6, y: cSav.y + 4, color: "#E87A48", burst: true });

  } else {
    // ==================== ACT 3 (4.72 -> 7.97s) ====================
    b1.style.display = "none";
    b3.style.display = "block";

    const dt = t - 4.72;
    const enterP = springPop(dt, 0.46);
    const rx = lerp(10, 1.8, enterP) + Math.sin(dt * 1.1) * 1.0;
    const ry = lerp(12, -1.0, enterP) + Math.cos(dt * 0.9) * 1.4;
    const sc = lerp(0.84, 1.0, enterP);
    const ty = lerp(55, 0, enterP) + Math.sin(dt * 1.3) * 5;

    b3.style.opacity = clamp(dt / 0.14).toFixed(3);
    b3.style.transform = `translate3d(0, ${ty.toFixed(1)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

    // Fresh green saved toast popping in at top-right of app window (4.86 -> 6.45s)
    const toastIn = springPop(t - 4.86, 0.34);
    const toastOut = invLerp(6.25, 6.50, t);
    const toastOp = clamp((t - 4.86) / 0.12) * (1 - toastOut);
    $("s3-toast").style.opacity = toastOp.toFixed(3);
    $("s3-toast").style.transform = `translateY(${lerp(-24, 0, toastIn).toFixed(1)}px) scale(${lerp(0.8, 1.0, toastIn).toFixed(4)})`;

    // Highlights on Clínica Sorriso card & Histórico buttons
    const hlCard = invLerp(4.95, 5.20, t) * (1 - invLerp(6.20, 6.45, t));
    const hlH1 = invLerp(6.22, 6.45, t) * (1 - invLerp(7.25, 7.45, t));
    const hlH2 = invLerp(7.25, 7.45, t);
    styleHighlight($("s3-hl-clinica"), hlCard, "#16A34A", "rgba(22,163,74,0.28)");
    styleHighlight($("s3-hl-hist1"), hlH1, "#E87A48", "rgba(232,122,72,0.48)");
    styleHighlight($("s3-hl-hist2"), hlH2, "#114B52", "rgba(17,75,82,0.38)");

    // Floating order history callout tag next to Clínica Sorriso's Histórico button (6.52 -> 7.97s)
    const calP = springPop(t - 6.52, 0.34);
    $("s3-callout").style.opacity = clamp((t - 6.52) / 0.12).toFixed(3);
    $("s3-callout").style.transform = `translateX(${lerp(-18, 0, calP).toFixed(1)}px) scale(${lerp(0.75, 1.0, calP).toFixed(4)})`;

    const vp3 = $("b3-vp");
    const h1 = getScreenCenterOfNorm(vp3, C.s3.btn_hist_clinica);
    const h2 = getScreenCenterOfNorm(vp3, C.s3.btn_hist_dona_lucia);

    cursorState = evalCursorTrack(t, [
      { t: 5.75, x: 920, y: 1120 },
      { t: 6.48, x: h1.x + 8, y: h1.y + 4, arcY: -36 },
      { t: 7.12, x: h1.x + 8, y: h1.y + 4 },
      { t: 7.46, x: h2.x + 8, y: h2.y + 4, arcY: 16 },
      { t: 7.97, x: h2.x + 8, y: h2.y + 4 },
    ]);
    if (t >= 6.48 && t <= 6.66) cursorPress = 0.83;
    activeClicks.push({ t: 6.52, x: h1.x + 8, y: h1.y + 4, color: "#E87A48", burst: true });
  }

  // Render SVG cursor & concentric click ripples
  if (cursorState.visible) {
    cursorEl.style.opacity = (cursorState.opacity ?? 1).toFixed(3);
    cursorEl.style.transform = `translate3d(${(cursorState.x - 8).toFixed(1)}px, ${(cursorState.y - 6).toFixed(1)}px, 0) scale(${cursorPress.toFixed(3)}) rotate(${cursorState.tilt.toFixed(2)}deg)`;
  } else {
    cursorEl.style.opacity = "0";
  }
  renderRipples(t, activeClicks);
};
