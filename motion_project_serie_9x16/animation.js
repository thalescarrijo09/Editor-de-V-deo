/**
 * Sinal e Prazo — Série "Na Prática" (2/6 a 6/6) — 1080x1920 60fps Deterministic Motion Engine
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

function formatBRL(v) {
  const fixed = Math.max(0, v).toFixed(2);
  const [intPart, decPart] = fixed.split(".");
  return `R$ ${intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ".")},${decPart}`;
}

function placeBox(el, box, padX = 0, padY = 0) {
  el.style.left = ((box.x - padX) * 100).toFixed(4) + "%";
  el.style.top = ((box.y - padY) * 100).toFixed(4) + "%";
  el.style.width = ((box.w + padX * 2) * 100).toFixed(4) + "%";
  el.style.height = ((box.h + padY * 2) * 100).toFixed(4) + "%";
}

function getScreenCenterOfNorm(containerEl, box) {
  const r = containerEl.getBoundingClientRect();
  return { x: r.left + r.width * box.cx, y: r.top + r.height * box.cy };
}

function evalCursorTrack(t, keys) {
  if (!keys.length || t < keys[0].t || t > keys[keys.length - 1].t) {
    return { visible: false, x: 0, y: 0, tilt: 0, opacity: 0 };
  }
  let idx = 0;
  for (let i = 0; i < keys.length - 1; i++) {
    if (t >= keys[i].t && t <= keys[i + 1].t) { idx = i; break; }
  }
  const a = keys[idx], b = keys[idx + 1] || a;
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

function fitBrowserInSafeBand(frameEl, imgW, imgH, bandTop = 386, bandBot = 1356, maxW = 948) {
  const maxH = bandBot - bandTop - 42; // minus 42px browser bar
  const sc = Math.min(maxW / imgW, maxH / imgH);
  const w = Math.round(imgW * sc);
  const totalH = Math.round(imgH * sc) + 42;
  const top = Math.round(bandTop + (bandBot - bandTop - totalH) * 0.5);
  frameEl.style.width = w + "px";
  frameEl.style.marginLeft = (-Math.round(w / 2)) + "px";
  frameEl.style.top = top + "px";
  return { w, totalH, top, scale: sc };
}

function animateHeadline(el, t, tIn, tOut, isLast = false) {
  if (t < tIn || (!isLast && t > tOut)) { el.style.opacity = "0"; return; }
  const sp = springPop(t - tIn, 0.34);
  const outP = isLast ? 0 : invLerp(tOut - 0.18, tOut, t);
  const op = clamp((t - tIn) / 0.12) * (1 - easeInCubic(outP));
  const dy = lerp(24, 0, sp) + lerp(0, -22, easeInCubic(outP));
  el.style.opacity = op.toFixed(3);
  el.style.transform = `translateY(${dy.toFixed(1)}px) scale(${lerp(0.90, 1.0, sp).toFixed(4)})`;
}

function animateCaption(el, t, tIn, tOut, tiltDeg = -1.3, isLast = false) {
  if (t < tIn || (!isLast && t > tOut)) { el.style.opacity = "0"; return; }
  const sp = springPop(t - tIn, 0.32);
  const outP = isLast ? 0 : invLerp(tOut - 0.18, tOut, t);
  const op = clamp((t - tIn) / 0.12) * (1 - easeInCubic(outP));
  const sc = lerp(0.76, 1.0, sp) * lerp(1.0, 0.88, easeInCubic(outP));
  const dy = lerp(32, 0, sp) + lerp(0, 20, easeInCubic(outP));
  const wob = Math.sin((t - tIn) * 3.0) * 0.50;
  el.style.opacity = op.toFixed(3);
  el.style.transform = `translateY(${dy.toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${(tiltDeg + wob).toFixed(2)}deg)`;
}

function swooshHTML(text) {
  return `<span class="swoosh-wrap">${text}<svg class="swoosh-svg" viewBox="0 0 320 14" fill="none" preserveAspectRatio="none"><path id="cap3-swoosh" d="M4 10 C 86 2, 234 2, 316 9" stroke="#E87A48" stroke-width="6.5" stroke-linecap="round"/></svg></span>`;
}

const EP_CONFIGS = {
  ep2: {
    badge: "NA PRÁTICA 2/6",
    tag: "Sinal + Restante",
    cuts: [2.95, 5.75, 7.87],
    urls: ["app.sinaleprazo.com.br/pedidos/novo", "app.sinaleprazo.com.br/pedidos", "app.sinaleprazo.com.br/pedidos"],
    imgs: ["assets/ep2_s1.png", "assets/ep2_s2.png", "assets/ep2_s3.png"],
    headlines: ["Lançar um projeto<br/>com sinal", "R$ 18.400, sinal de<br/>R$ 9.200", "E o card entra<br/>no quadro"],
    caps: [
      `Total, sinal e restante,&nbsp;<span class="hl-gold">sem conta de cabeça</span>`,
      `O restante fica visível até entrar`,
      `Na etapa certa, com o&nbsp;${swooshHTML("prazo marcado")}`,
    ],
  },
  ep3: {
    badge: "NA PRÁTICA 3/6",
    tag: "Quadro Kanban",
    cuts: [2.95, 5.75, 8.14],
    urls: ["app.sinaleprazo.com.br/pedidos", "app.sinaleprazo.com.br/pedidos", "app.sinaleprazo.com.br/pedidos"],
    imgs: ["assets/ep3_s1_no_card.png", "assets/ep3_s2.png", "assets/ep3_s3.png"],
    headlines: ["Mover de etapa", "Orçamento, medição,<br/>produção, instalação", "Todo mundo vê<br/>onde está"],
    caps: [
      `Arrastou,&nbsp;<span class="hl-gold">mudou de etapa</span>`,
      `As etapas são as da sua loja`,
      `Sem perguntar no&nbsp;${swooshHTML("grupo do WhatsApp")}`,
    ],
  },
  ep4: {
    badge: "NA PRÁTICA 4/6",
    tag: "Caixa em Tempo Real",
    cuts: [2.95, 5.75, 8.21],
    urls: ["app.sinaleprazo.com.br/pedidos", "app.sinaleprazo.com.br/painel", "app.sinaleprazo.com.br/painel"],
    imgs: ["assets/ep4_s1.png", "assets/ep4_s2.png", "assets/ep4_s3.png"],
    headlines: ["Receber o restante", "O painel atualiza<br/>na hora", "Dinheiro contado<br/>uma vez só"],
    caps: [
      `Recebeu?&nbsp;<span class="hl-gold">Marca como pago</span>`,
      `Entrou, saiu, saldo e a receber`,
      `Sinal e restante somam o total,&nbsp;${swooshHTML("sem duplicar")}`,
    ],
  },
  ep5: {
    badge: "NA PRÁTICA 5/6",
    tag: "Alertas de Prazo",
    cuts: [2.85, 5.45, 6.61],
    urls: ["app.sinaleprazo.com.br/pedidos", "app.sinaleprazo.com.br/pedidos", "app.sinaleprazo.com.br/painel"],
    imgs: ["assets/ep5_s1.png", "assets/ep5_s2.png", "assets/ep5_s3.png"],
    headlines: ["O que vence<br/>essa semana?", "Vencido aparece<br/>em vermelho", "Prazo sob controle"],
    caps: [
      `Num olhar,&nbsp;<span class="hl-gold">sem abrir o caderno</span>`,
      `Antes de a cliente cobrar`,
      `Tudo organizado,&nbsp;${swooshHTML("do sinal à entrega")}`,
    ],
  },
  ep6: {
    badge: "NA PRÁTICA 6/6",
    tag: "Estoque + Caixa",
    cuts: [3.00, 5.70, 7.74],
    urls: ["app.sinaleprazo.com.br/estoque", "app.sinaleprazo.com.br/compras", "app.sinaleprazo.com.br/painel"],
    imgs: ["assets/ep6_s1.png", "assets/ep6_s2.png", "assets/ep6_s3.png"],
    headlines: ["Estoque de insumos", "Compras e despesas", "E o painel fecha<br/>a conta"],
    caps: [
      `Chapa, dobradiça e corrediça&nbsp;<span class="hl-gold">sob controle</span>`,
      `O que saiu, registrado na hora`,
      `${swooshHTML("Entrou menos saiu")}, sem planilha paralela`,
    ],
  },
};

let EP = "ep2";
let CFG = null;
let C = null;
const $ = (id) => document.getElementById(id);

window.__initEpisode = function (epName, allCoords) {
  EP = epName;
  CFG = EP_CONFIGS[epName];
  C = allCoords[epName];

  $("ep-badge").textContent = CFG.badge;
  $("tag-badge").textContent = CFG.tag;
  for (let i = 0; i < 3; i++) {
    $(`hl-${i + 1}`).innerHTML = CFG.headlines[i];
    $(`cap-${i + 1}`).innerHTML = CFG.caps[i];
    $(`b${i + 1}-url`).innerHTML = `<span class="url-lock"></span>${CFG.urls[i]}`;
    $(`b${i + 1}-img`).src = CFG.imgs[i];
  }

  // Fit all 3 browser frames strictly inside the safe vertical band (NEVER overlaps header or captions!)
  fitBrowserInSafeBand($("b1-frame"), C.s1_size[0], C.s1_size[1], 386, 1348, 940);
  // Leave room for stage chips in ep3 Act 2 (bandBot=1150)
  const b2Bot = EP === "ep3" ? 1145 : 1348;
  fitBrowserInSafeBand($("b2-frame"), C.s2_size[0], C.s2_size[1], 386, b2Bot, 944);
  const b3Bot = EP === "ep6" ? 1230 : 1348;
  fitBrowserInSafeBand($("b3-frame"), C.s3_size[0], C.s3_size[1], 386, b3Bot, 944);

  // Episode-specific calibrated overlay setup
  if (EP === "ep2") {
    placeBox($("ep2-f-total"), C.s1_total, -0.002, -0.001);
    placeBox($("ep2-f-sinal"), C.s1_sinal, -0.002, -0.001);
    placeBox($("ep2-f-prazo"), C.s1_prazo, -0.002, -0.001);
    placeBox($("b2-hl0"), C.s2_total);
    placeBox($("b2-hl1"), C.s2_sinal);
    placeBox($("b2-hl2"), C.s2_restante);
    $("b2-toast").innerHTML = "✓ Restante calculado na hora!";
    placeBox($("b3-hl0"), C.s3_card_clinica);
    placeBox($("b3-hl1"), C.s3_card_lucia);
    $("b3-toast").innerHTML = "✓ Projeto lançado no quadro!";
  } else if (EP === "ep3") {
    $("ep3-drag").style.display = "block";
    placeBox($("ep3-drag"), C.s1_card_clinica);
    placeBox($("b1-hl0"), C.s1_col_medicao);
    placeBox($("b2-hl0"), C.s2_col1);
    placeBox($("b2-hl1"), C.s2_col2);
    placeBox($("b2-hl2"), C.s2_col3);
    placeBox($("b3-hl0"), C.s3_card_lucia);
    placeBox($("b3-hl1"), C.s3_card_prado);
    $("b3-toast").innerHTML = "✓ Etapa atualizada para a equipe!";
    $("sub-strip").innerHTML = `
      <div id="stg-0" class="stage-chip"><span class="num">1</span>Orçamento</div>
      <div id="stg-1" class="stage-chip"><span class="num">2</span>Medição</div>
      <div id="stg-2" class="stage-chip"><span class="num">3</span>Produção</div>
      <div id="stg-3" class="stage-chip"><span class="num">4</span>Instalação</div>
    `;
  } else if (EP === "ep4") {
    const tog = $("ep4-toggle-ui");
    tog.style.display = "flex";
    placeBox(tog, C.s1_toggle);
    placeBox($("b1-hl0"), C.s1_btn_finalizar, 0.004, 0.004);

    // Calibrated KPI boxes & rolling counters in ep4_s2
    placeBox($("b2-hl0"), C.s2_a_receber);
    placeBox($("b2-hl1"), C.s2_rec_mes);
    placeBox($("b2-hl2"), C.s2_lucro_mes);
    placeBox($("b2-hl3"), C.s2_saldo_geral);
    const kMap = [
      ["ep4-k-rec", C.s2_a_receber_val, "18px"],
      ["ep4-k-rmes", C.s2_rec_mes_val, "18px"],
      ["ep4-k-cmes", C.s2_custos_mes_val, "18px"],
      ["ep4-k-lmes", C.s2_lucro_mes_val, "18px"],
      ["ep4-k-saldo", C.s2_saldo_geral_val, "23px"],
    ];
    for (const [id, b, fs] of kMap) {
      if (!b) continue;
      const el = $(id);
      const hMult = id === "ep4-k-saldo" ? 1.12 : 0.72;
      el.style.left = (b.x * 100).toFixed(4) + "%";
      el.style.top = (b.y * 100).toFixed(4) + "%";
      el.style.width = ((b.w + 0.04) * 100).toFixed(4) + "%";
      el.style.height = ((b.h * hMult) * 100).toFixed(4) + "%";
      el.style.fontSize = fs;
    }
    $("b2-toast").innerHTML = "✓ Painel atualizado na hora!";
    placeBox($("b3-hl0"), C.s3_rec_mes);
    placeBox($("b3-hl1"), C.s3_saldo);
    $("b3-toast").innerHTML = "✓ Zero duplicação no caixa!";
  } else if (EP === "ep5") {
    placeBox($("b1-hl0"), C.s1_pill_vencidos);
    placeBox($("b1-hl1"), C.s1_pill_pagamentos);
    placeBox($("b2-hl0"), C.s2_vencido);
    placeBox($("b2-hl1"), C.s2_restante);
    placeBox($("b3-hl0"), C.s3_lucro);
    $("b3-toast").innerHTML = "✓ Prazos e caixa sob controle!";
  } else if (EP === "ep6") {
    placeBox($("b1-hl0"), C.s1_row1);
    placeBox($("b1-hl1"), C.s1_row2);
    placeBox($("b1-hl2"), C.s1_row3);
    placeBox($("b2-hl0"), C.s2_row1);
    placeBox($("b2-hl1"), C.s2_row2);
    $("b2-toast").innerHTML = "✓ Saída registrada na hora!";
    placeBox($("b3-hl0"), C.s3_rec);
    placeBox($("b3-hl1"), C.s3_custos);
    placeBox($("b3-hl2"), C.s3_saldo);
    $("sub-strip").style.top = "1255px";
    $("sub-strip").innerHTML = `<div class="eq-chip"><span style="color:#15803D">R$ 46.475</span><span>−</span><span style="color:#DC2626">R$ 16.200</span><span>=</span><span style="color:#114B52;background:#FEF3C7;padding:4px 14px;border-radius:10px;">R$ 30.275</span></div>`;
  }

  // Prep SVG underline swoosh on cap-3
  const sw = $("cap3-swoosh");
  if (sw) {
    const swLen = sw.getTotalLength();
    sw.style.strokeDasharray = swLen;
    sw.style.strokeDashoffset = swLen;
    sw.dataset.len = swLen;
  }
};

function typeInto(fieldId, txtId, caretId, str, t, tStart, tEnd, tFocusEnd) {
  const f = $(fieldId);
  const focus = t >= tStart && t < tFocusEnd;
  if (t < tStart) { f.style.opacity = "0"; return; }
  f.style.opacity = "1";
  f.style.border = focus ? "2px solid #2563EB" : "1.2px solid #CBD5E1";
  f.style.boxShadow = focus ? "0 0 0 3px rgba(37,99,235,0.18)" : "none";
  const frac = invLerp(tStart + 0.04, tEnd, t);
  $(txtId).textContent = str.slice(0, Math.min(str.length, Math.ceil(frac * str.length)));
  $(caretId).style.display = focus && Math.floor(t * 7) % 2 === 0 ? "inline-block" : "none";
}

function animateToast(el, t, tIn, tOut = 99) {
  if (t < tIn || t > tOut) { el.style.opacity = "0"; return; }
  const sp = springPop(t - tIn, 0.34);
  const outP = tOut < 50 ? invLerp(tOut - 0.2, tOut, t) : 0;
  el.style.opacity = (clamp((t - tIn) / 0.12) * (1 - outP)).toFixed(3);
  el.style.transform = `translateY(${lerp(-22, 0, sp).toFixed(1)}px) scale(${lerp(0.8, 1.0, sp).toFixed(4)})`;
}

window.renderFrame = function (frameIdx, fps) {
  const t = frameIdx / fps;
  const [c1, c2, cEnd] = CFG.cuts;

  $("bg-dots").style.transform = `translate(${((t * 16) % 38).toFixed(2)}px, ${((t * 11) % 38).toFixed(2)}px)`;

  const epSp = springPop(t - 0.04, 0.40);
  $("ep-badge").style.transform = `scale(${(lerp(0.65, 1.0, epSp) * (1 + Math.sin(t * 4.2) * 0.02)).toFixed(4)})`;
  const tagSp = springPop(t - 0.28, 0.38);
  $("tag-badge").style.opacity = clamp((t - 0.28) / 0.14).toFixed(3);
  $("tag-badge").style.transform = `scale(${lerp(0.65, 1.0, tagSp).toFixed(4)})`;

  animateHeadline($("hl-1"), t, 0.06, c1, false);
  animateHeadline($("hl-2"), t, c1, c2, false);
  animateHeadline($("hl-3"), t, c2, cEnd + 1, true);

  animateCaption($("cap-1"), t, 0.38, c1 - 0.04, -1.3, false);
  animateCaption($("cap-2"), t, c1 + 0.06, c2 - 0.04, 1.2, false);
  animateCaption($("cap-3"), t, c2 + 0.06, cEnd + 1, -1.1, true);

  const sw = $("cap3-swoosh");
  if (sw) {
    const swLen = parseFloat(sw.dataset.len || "320");
    const swP = easeOutCubic(invLerp(c2 + 0.45, c2 + 1.15, t));
    sw.style.strokeDashoffset = (swLen * (1 - swP)).toFixed(2);
  }

  const ftP = springPop(t - 0.18, 0.44);
  $("brand-footer").style.opacity = clamp((t - 0.18) / 0.20).toFixed(3);
  $("brand-footer").style.transform = `translateY(${lerp(22, 0, ftP).toFixed(1)}px)`;

  const act = t < c1 ? 1 : (t < c2 ? 2 : 3);
  $("b1-frame").style.display = act === 1 ? "block" : "none";
  $("b2-frame").style.display = act === 2 ? "block" : "none";
  $("b3-frame").style.display = act === 3 ? "block" : "none";
  $("sub-strip").style.opacity = "0";
  $("b2-sparkle").style.opacity = "0";

  // Smooth 2.5D browser frame entrance, breathing drift, and exit transition
  const frameEl = $(`b${act}-frame`);
  const tStart = act === 1 ? 0 : (act === 2 ? c1 : c2);
  const tNext = act === 1 ? c1 : (act === 2 ? c2 : 99);
  const dt = t - tStart;
  const enterP = springPop(dt, 0.46);
  const outP = act < 3 ? easeInCubic(invLerp(tNext - 0.24, tNext, t)) : 0;

  let shakeX = 0;
  if (EP === "ep5" && act === 2) {
    const swin = invLerp(3.35, 3.92, t);
    if (swin > 0 && swin < 1) shakeX = Math.sin(swin * Math.PI * 4) * (1 - swin) * 11;
  }

  const rx = lerp(11, 1.5, enterP) + Math.sin(dt * 1.1) * 1.0;
  const ry = lerp(act === 2 ? 12 : -11, act === 2 ? -0.6 : 0.6, enterP) + Math.cos(dt * 0.9) * 1.3;
  const sc = lerp(0.86, 1.0, enterP) * lerp(1.0, 0.92, outP);
  const tx = shakeX + lerp(act === 2 ? 90 : 0, act === 1 ? -90 : (act === 2 ? -90 : 0), outP);
  const ty = lerp(42, 0, enterP) + Math.sin(dt * 1.2) * 4;

  frameEl.style.opacity = (clamp(dt / 0.14) * (1 - outP)).toFixed(3);
  frameEl.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

  let cursorState = { visible: false };
  let activeClicks = [];
  let cursorPress = 1.0;

  // ===================== EP2 CHOREOGRAPHY =====================
  if (EP === "ep2") {
    if (act === 1) {
      // Live typing synced to "total (1.2s), sinal pago (1.8s) e prazo (2.3s)"
      typeInto("ep2-f-total", "ep2-t-total", "ep2-c-total", "18.400,00", t, 0.90, 1.50, 1.62);
      typeInto("ep2-f-sinal", "ep2-t-sinal", "ep2-c-sinal", "9.200,00", t, 1.62, 2.15, 2.24);
      typeInto("ep2-f-prazo", "ep2-t-prazo", "ep2-c-prazo", "09/01/2027", t, 2.24, 2.74, 2.95);
      const vp = $("b1-vp");
      const pT = getScreenCenterOfNorm(vp, C.s1_total);
      const pS = getScreenCenterOfNorm(vp, C.s1_sinal);
      const pP = getScreenCenterOfNorm(vp, C.s1_prazo);
      cursorState = evalCursorTrack(t, [
        { t: 0.45, x: 920, y: 1200 },
        { t: 0.90, x: pT.x, y: pT.y },
        { t: 1.48, x: pT.x, y: pT.y },
        { t: 1.64, x: pS.x, y: pS.y },
        { t: 2.14, x: pS.x, y: pS.y },
        { t: 2.26, x: pP.x, y: pP.y, arcY: 12 },
        { t: 2.85, x: pP.x, y: pP.y },
      ]);
      if ((t >= 0.88 && t <= 1.00) || (t >= 1.62 && t <= 1.74) || (t >= 2.24 && t <= 2.36)) cursorPress = 0.84;
      activeClicks.push({ t: 0.90, x: pT.x, y: pT.y, color: "#2563EB" });
      activeClicks.push({ t: 1.64, x: pS.x, y: pS.y, color: "#2563EB" });
      activeClicks.push({ t: 2.26, x: pP.x, y: pP.y, color: "#E87A48" });
    } else if (act === 2) {
      const h0 = invLerp(3.15, 3.38, t) * (1 - invLerp(3.85, 4.08, t));
      const h1 = invLerp(3.88, 4.10, t) * (1 - invLerp(4.45, 4.68, t));
      const h2 = invLerp(4.45, 4.72, t);
      styleHighlight($("b2-hl0"), h0, "#114B52", "rgba(17,75,82,0.28)");
      styleHighlight($("b2-hl1"), h1, "#15803D", "rgba(21,128,61,0.30)");
      styleHighlight($("b2-hl2"), h2 * (0.78 + 0.22 * Math.sin(t * 8)), "#E87A48", "rgba(232,122,72,0.44)");
      animateToast($("b2-toast"), t, 4.55, 5.70);
      const spk = $("b2-sparkle");
      if (h2 > 0.05) {
        spk.style.left = ((C.s2_restante.x + C.s2_restante.w - 0.04) * 100).toFixed(2) + "%";
        spk.style.top = ((C.s2_restante.y - 0.015) * 100).toFixed(2) + "%";
        spk.style.opacity = h2.toFixed(3);
        spk.style.transform = `scale(${(0.75 + 0.3 * Math.abs(Math.sin(t * 6))).toFixed(3)}) rotate(${(t * 90).toFixed(1)}deg)`;
      }
      const vp = $("b2-vp");
      const pR = getScreenCenterOfNorm(vp, C.s2_restante);
      cursorState = evalCursorTrack(t, [
        { t: 3.40, x: 900, y: 1120 },
        { t: 4.58, x: pR.x + 80, y: pR.y + 4 },
        { t: 5.60, x: pR.x + 80, y: pR.y + 4 },
      ]);
      activeClicks.push({ t: 4.58, x: pR.x + 80, y: pR.y + 4, color: "#E87A48" });
    } else {
      animateToast($("b3-toast"), t, 5.90);
      styleHighlight($("b3-hl0"), invLerp(5.95, 6.20, t) * (1 - invLerp(6.75, 6.95, t)), "#15803D", "rgba(21,128,61,0.32)");
      styleHighlight($("b3-hl1"), invLerp(6.75, 7.00, t), "#E87A48", "rgba(232,122,72,0.40)");
      const vp = $("b3-vp");
      const pL = getScreenCenterOfNorm(vp, C.s3_card_lucia);
      cursorState = evalCursorTrack(t, [
        { t: 6.10, x: 920, y: 1150 },
        { t: 6.85, x: pL.x + 15, y: pL.y + 10 },
        { t: 7.80, x: pL.x + 15, y: pL.y + 10 },
      ]);
      activeClicks.push({ t: 6.85, x: pL.x + 15, y: pL.y + 10, color: "#E87A48" });
    }
  }

  // ===================== EP3 CHOREOGRAPHY =====================
  if (EP === "ep3") {
    if (act === 1) {
      // REAL live Kanban card lift & drag of Clínica Sorriso toward Medição (1.10 -> 2.55s)
      const liftIn = easeOutCubic(invLerp(1.12, 1.36, t));
      const dragOut = easeInOutCubic(invLerp(1.34, 2.02, t));
      const dragBack = easeInOutCubic(invLerp(2.14, 2.56, t));
      const liftOut = easeInCubic(invLerp(2.44, 2.66, t));
      const liftAmt = clamp(liftIn - liftOut);
      const dragFrac = clamp(dragOut - dragBack);
      const dxCard = dragFrac * 245;
      const dyCard = -liftAmt * 18 - dragFrac * 14;
      const rotCard = -liftAmt * 2.6 + dragFrac * 4.0;
      const scCard = 1 + liftAmt * 0.065;
      const dragEl = $("ep3-drag");
      dragEl.style.transform = `translate(${dxCard.toFixed(1)}px, ${dyCard.toFixed(1)}px) scale(${scCard.toFixed(4)}) rotate(${rotCard.toFixed(2)}deg)`;
      dragEl.style.boxShadow = liftAmt > 0.02
        ? `0 ${(18 * liftAmt).toFixed(1)}px ${(38 * liftAmt).toFixed(1)}px rgba(17, 45, 50, ${(0.34 * liftAmt).toFixed(3)})`
        : "none";
      styleHighlight($("b1-hl0"), dragFrac, "#E87A48", "rgba(232,122,72,0.36)");

      const vp = $("b1-vp");
      const cBase = getScreenCenterOfNorm(vp, C.s1_card_clinica);
      const cDrag = { x: cBase.x + 235, y: cBase.y - 24 };
      cursorState = evalCursorTrack(t, [
        { t: 0.45, x: 920, y: 1120 },
        { t: 1.12, x: cBase.x + 12, y: cBase.y + 8 },
        { t: 1.34, x: cBase.x + 12, y: cBase.y + 4 },
        { t: 2.02, x: cDrag.x + 12, y: cDrag.y + 4, arcY: -20 },
        { t: 2.14, x: cDrag.x + 12, y: cDrag.y + 4 },
        { t: 2.56, x: cBase.x + 12, y: cBase.y + 8, arcY: -14 },
        { t: 2.85, x: cBase.x + 12, y: cBase.y + 8 },
      ]);
      if (t >= 1.12 && t <= 2.48) cursorPress = 0.84;
      activeClicks.push({ t: 1.12, x: cBase.x + 12, y: cBase.y + 8, color: "#E87A48" });
    } else if (act === 2) {
      // 4 animated stage chips synced to "orçamento, medição, produção e instalação"
      $("sub-strip").style.top = "1165px";
      $("sub-strip").style.opacity = clamp((t - c1) / 0.18).toFixed(3);
      const stTimes = [3.15, 3.80, 4.45, 5.05];
      for (let i = 0; i < 4; i++) {
        const el = $(`stg-${i}`);
        const lit = t >= stTimes[i];
        el.classList.toggle("active", lit);
        const sp = springPop(t - (c1 + 0.08 + i * 0.06), 0.34);
        const boost = lit ? lerp(1.12, 1.02, clamp((t - stTimes[i]) / 0.30)) : 1.0;
        el.style.transform = `scale(${(lerp(0.75, 1.0, sp) * boost).toFixed(4)})`;
      }
      styleHighlight($("b2-hl0"), invLerp(3.10, 3.30, t) * (1 - invLerp(3.75, 3.95, t)), "#114B52", "rgba(17,75,82,0.28)");
      styleHighlight($("b2-hl1"), invLerp(3.75, 3.95, t) * (1 - invLerp(4.40, 4.60, t)), "#E87A48", "rgba(232,122,72,0.34)");
      styleHighlight($("b2-hl2"), invLerp(4.40, 4.60, t), "#114B52", "rgba(17,75,82,0.28)");

      const vp = $("b2-vp");
      const k0 = getScreenCenterOfNorm(vp, C.s2_col1);
      const k1 = getScreenCenterOfNorm(vp, C.s2_col2);
      const k2 = getScreenCenterOfNorm(vp, C.s2_col3);
      cursorState = evalCursorTrack(t, [
        { t: 3.05, x: 160, y: 1120 },
        { t: 3.35, x: k0.x, y: k0.y },
        { t: 3.95, x: k1.x, y: k1.y },
        { t: 4.65, x: k2.x, y: k2.y },
        { t: 5.55, x: k2.x, y: k2.y },
      ]);
    } else {
      animateToast($("b3-toast"), t, 5.95);
      styleHighlight($("b3-hl0"), invLerp(6.00, 6.25, t) * (1 - invLerp(7.05, 7.25, t)), "#E87A48", "rgba(232,122,72,0.34)");
      styleHighlight($("b3-hl1"), invLerp(7.05, 7.25, t), "#114B52", "rgba(17,75,82,0.30)");
      const vp = $("b3-vp");
      const pL = getScreenCenterOfNorm(vp, C.s3_card_lucia);
      const pP = getScreenCenterOfNorm(vp, C.s3_card_prado);
      cursorState = evalCursorTrack(t, [
        { t: 5.95, x: 920, y: 1150 },
        { t: 6.45, x: pL.x, y: pL.y },
        { t: 6.95, x: pL.x, y: pL.y },
        { t: 7.35, x: pP.x - 40, y: pP.y },
        { t: 8.05, x: pP.x - 40, y: pP.y },
      ]);
    }
  }

  // ===================== EP4 CHOREOGRAPHY =====================
  if (EP === "ep4") {
    if (act === 1) {
      // Animated green toggle switch clicks ON at 1.48s, then click Finalizar at 2.38s!
      const togP = easeInOutCubic(invLerp(1.48, 1.72, t));
      const tog = $("ep4-toggle-ui");
      const knob = $("ep4-toggle-knob");
      tog.style.background = togP > 0.4 ? "#16A34A" : "#CBD5E1";
      tog.style.boxShadow = togP > 0.4 ? "0 0 18px rgba(22,163,74,0.55)" : "inset 0 1px 3px rgba(0,0,0,0.18)";
      knob.style.transform = `translateX(${(togP * 20).toFixed(1)}px)`;

      styleHighlight($("b1-hl0"), invLerp(2.15, 2.35, t), "#16A34A", "rgba(22,163,74,0.55)");

      const vp = $("b1-vp");
      const pTog = getScreenCenterOfNorm(vp, C.s1_toggle);
      const pFin = getScreenCenterOfNorm(vp, C.s1_btn_finalizar);
      cursorState = evalCursorTrack(t, [
        { t: 0.65, x: 900, y: 1200 },
        { t: 1.46, x: pTog.x, y: pTog.y },
        { t: 1.90, x: pTog.x, y: pTog.y },
        { t: 2.36, x: pFin.x, y: pFin.y, arcY: 16 },
        { t: 2.85, x: pFin.x, y: pFin.y },
      ]);
      if ((t >= 1.46 && t <= 1.62) || (t >= 2.36 && t <= 2.52)) cursorPress = 0.83;
      activeClicks.push({ t: 1.48, x: pTog.x, y: pTog.y, color: "#16A34A" });
      activeClicks.push({ t: 2.38, x: pFin.x, y: pFin.y, color: "#16A34A", burst: true });
    } else if (act === 2) {
      // Rolling BRL KPI counters synced to "o painel atualiza na hora"
      animateToast($("b2-toast"), t, 3.12, 5.65);
      const kpis = [
        { id: "ep4-k-rec", t0: 3.15, dur: 0.90, target: 25175 },
        { id: "ep4-k-rmes", t0: 3.35, dur: 0.95, target: 46475 },
        { id: "ep4-k-cmes", t0: 3.55, dur: 0.90, target: 16200 },
        { id: "ep4-k-lmes", t0: 3.75, dur: 0.95, target: 30275 },
        { id: "ep4-k-saldo", t0: 4.00, dur: 1.00, target: 30275 },
      ];
      for (const k of kpis) {
        const el = $(k.id);
        const p = easeOutCubic(invLerp(k.t0, k.t0 + k.dur, t));
        el.style.opacity = "1";
        el.textContent = formatBRL(k.target * p);
        const pop = p > 0 && p < 1 ? 1 + Math.sin(p * Math.PI) * 0.06 : 1;
        el.style.transform = `scale(${pop.toFixed(4)})`;
      }
      styleHighlight($("b2-hl0"), invLerp(3.15, 3.35, t) * (1 - invLerp(3.95, 4.15, t)), "#2563EB", "rgba(37,99,235,0.34)");
      styleHighlight($("b2-hl1"), invLerp(3.55, 3.75, t) * (1 - invLerp(4.45, 4.65, t)), "#15803D", "rgba(21,128,61,0.34)");
      styleHighlight($("b2-hl3"), invLerp(4.30, 4.55, t), "#114B52", "rgba(17,75,82,0.36)");

      const vp = $("b2-vp");
      const pSal = getScreenCenterOfNorm(vp, C.s2_saldo_geral);
      cursorState = evalCursorTrack(t, [
        { t: 3.25, x: 920, y: 1180 },
        { t: 4.45, x: pSal.x - 100, y: pSal.y + 8 },
        { t: 5.55, x: pSal.x - 100, y: pSal.y + 8 },
      ]);
      activeClicks.push({ t: 4.45, x: pSal.x - 100, y: pSal.y + 8, color: "#15803D" });
    } else {
      animateToast($("b3-toast"), t, 5.95);
      styleHighlight($("b3-hl0"), invLerp(6.00, 6.25, t) * (1 - invLerp(6.95, 7.15, t)), "#15803D", "rgba(21,128,61,0.34)");
      styleHighlight($("b3-hl1"), invLerp(6.75, 7.05, t), "#114B52", "rgba(17,75,82,0.38)");
      const vp = $("b3-vp");
      const pS = getScreenCenterOfNorm(vp, C.s3_saldo);
      cursorState = evalCursorTrack(t, [
        { t: 6.10, x: 900, y: 1180 },
        { t: 6.95, x: pS.x - 160, y: pS.y + 10 },
        { t: 8.10, x: pS.x - 160, y: pS.y + 10 },
      ]);
      activeClicks.push({ t: 6.95, x: pS.x - 160, y: pS.y + 10, color: "#16A34A" });
    }
  }

  // ===================== EP5 CHOREOGRAPHY =====================
  if (EP === "ep5") {
    if (act === 1) {
      const p0 = invLerp(0.75, 0.98, t) * (1 - invLerp(1.75, 1.98, t));
      const p1 = invLerp(1.80, 2.02, t);
      styleHighlight($("b1-hl0"), p0 * (0.75 + 0.25 * Math.sin(t * 9)), "#DC2626", "rgba(220,38,38,0.44)");
      styleHighlight($("b1-hl1"), p1, "#F59E0B", "rgba(245,158,11,0.38)");
      const vp = $("b1-vp");
      const q0 = getScreenCenterOfNorm(vp, C.s1_pill_vencidos);
      const q1 = getScreenCenterOfNorm(vp, C.s1_pill_pagamentos);
      cursorState = evalCursorTrack(t, [
        { t: 0.45, x: 920, y: 1150 },
        { t: 0.95, x: q0.x, y: q0.y },
        { t: 1.65, x: q0.x, y: q0.y },
        { t: 2.02, x: q1.x, y: q1.y },
        { t: 2.75, x: q1.x, y: q1.y },
      ]);
      activeClicks.push({ t: 0.95, x: q0.x, y: q0.y, color: "#DC2626" });
    } else if (act === 2) {
      const redAmt = invLerp(3.15, 3.40, t) * (1 - invLerp(4.45, 4.70, t));
      const ambAmt = invLerp(4.40, 4.65, t);
      styleHighlight($("b2-hl0"), redAmt * (0.72 + 0.28 * Math.sin(t * 9.5)), "#DC2626", "rgba(220,38,38,0.50)");
      styleHighlight($("b2-hl1"), ambAmt, "#F59E0B", "rgba(245,158,11,0.46)");
      const spk = $("b2-sparkle");
      if (ambAmt > 0.05) {
        spk.style.left = ((C.s2_restante.x + C.s2_restante.w - 0.015) * 100).toFixed(2) + "%";
        spk.style.top = ((C.s2_restante.y - 0.04) * 100).toFixed(2) + "%";
        spk.style.opacity = ambAmt.toFixed(3);
        spk.style.transform = `scale(${(0.75 + 0.35 * Math.abs(Math.sin(t * 6))).toFixed(3)}) rotate(${(t * 90).toFixed(1)}deg)`;
      }
      const vp = $("b2-vp");
      const qV = getScreenCenterOfNorm(vp, C.s2_vencido);
      const qR = getScreenCenterOfNorm(vp, C.s2_restante);
      cursorState = evalCursorTrack(t, [
        { t: 3.00, x: 920, y: 1120 },
        { t: 3.38, x: qV.x + 8, y: qV.y + 4 },
        { t: 4.30, x: qV.x + 8, y: qV.y + 4 },
        { t: 4.65, x: qR.x + 12, y: qR.y + 4, arcY: 14 },
        { t: 5.38, x: qR.x + 12, y: qR.y + 4 },
      ]);
      activeClicks.push({ t: 3.38, x: qV.x + 8, y: qV.y + 4, color: "#DC2626", burst: true });
    } else {
      animateToast($("b3-toast"), t, 5.58);
      styleHighlight($("b3-hl0"), invLerp(5.60, 5.85, t), "#15803D", "rgba(21,128,61,0.40)");
    }
  }

  // ===================== EP6 CHOREOGRAPHY =====================
  if (EP === "ep6") {
    if (act === 1) {
      styleHighlight($("b1-hl0"), invLerp(0.65, 0.85, t) * (1 - invLerp(1.40, 1.60, t)), "#114B52", "rgba(17,75,82,0.28)");
      styleHighlight($("b1-hl1"), invLerp(1.45, 1.65, t) * (1 - invLerp(2.15, 2.35, t)), "#E87A48", "rgba(232,122,72,0.34)");
      styleHighlight($("b1-hl2"), invLerp(2.20, 2.40, t), "#15803D", "rgba(21,128,61,0.32)");
      const vp = $("b1-vp");
      const r1 = getScreenCenterOfNorm(vp, C.s1_row1);
      const r2 = getScreenCenterOfNorm(vp, C.s1_row2);
      const r3 = getScreenCenterOfNorm(vp, C.s1_row3);
      cursorState = evalCursorTrack(t, [
        { t: 0.45, x: 920, y: 1220 },
        { t: 0.88, x: r1.x - 100, y: r1.y },
        { t: 1.38, x: r1.x - 100, y: r1.y },
        { t: 1.65, x: r2.x - 100, y: r2.y, arcY: 10 },
        { t: 2.12, x: r2.x - 100, y: r2.y },
        { t: 2.40, x: r3.x - 100, y: r3.y, arcY: 10 },
        { t: 2.90, x: r3.x - 100, y: r3.y },
      ]);
    } else if (act === 2) {
      animateToast($("b2-toast"), t, 3.25, 5.60);
      styleHighlight($("b2-hl0"), invLerp(3.55, 3.80, t) * (1 - invLerp(4.50, 4.72, t)), "#DC2626", "rgba(220,38,38,0.34)");
      styleHighlight($("b2-hl1"), invLerp(4.55, 4.80, t), "#DC2626", "rgba(220,38,38,0.38)");
      const vp = $("b2-vp");
      const r1 = getScreenCenterOfNorm(vp, C.s2_row1);
      const r2 = getScreenCenterOfNorm(vp, C.s2_row2);
      cursorState = evalCursorTrack(t, [
        { t: 3.30, x: 920, y: 1180 },
        { t: 3.85, x: r1.x + 120, y: r1.y },
        { t: 4.45, x: r1.x + 120, y: r1.y },
        { t: 4.82, x: r2.x + 120, y: r2.y, arcY: 12 },
        { t: 5.55, x: r2.x + 120, y: r2.y },
      ]);
      activeClicks.push({ t: 4.82, x: r2.x + 120, y: r2.y, color: "#DC2626" });
    } else {
      // Equation chip: R$ 46.475 − R$ 16.200 = R$ 30.275
      const eqSp = springPop(t - 6.15, 0.36);
      $("sub-strip").style.opacity = clamp((t - 6.15) / 0.14).toFixed(3);
      $("sub-strip").style.transform = `scale(${lerp(0.76, 1.0, eqSp).toFixed(4)})`;

      styleHighlight($("b3-hl0"), invLerp(5.85, 6.08, t) * (1 - invLerp(6.48, 6.68, t)), "#15803D", "rgba(21,128,61,0.38)");
      styleHighlight($("b3-hl1"), invLerp(6.35, 6.58, t) * (1 - invLerp(6.95, 7.15, t)), "#DC2626", "rgba(220,38,38,0.38)");
      styleHighlight($("b3-hl2"), invLerp(6.85, 7.10, t), "#114B52", "rgba(17,75,82,0.44)");

      const vp = $("b3-vp");
      const pS = getScreenCenterOfNorm(vp, C.s3_saldo);
      cursorState = evalCursorTrack(t, [
        { t: 6.20, x: 920, y: 1120 },
        { t: 7.05, x: pS.x - 110, y: pS.y + 8 },
        { t: 7.70, x: pS.x - 110, y: pS.y + 8 },
      ]);
      activeClicks.push({ t: 7.05, x: pS.x - 110, y: pS.y + 8, color: "#15803D", burst: true });
    }
  }

  // Render SVG cursor & concentric click ripples
  const cursorEl = $("svg-cursor");
  if (cursorState.visible) {
    cursorEl.style.opacity = (cursorState.opacity ?? 1).toFixed(3);
    cursorEl.style.transform = `translate3d(${(cursorState.x - 8).toFixed(1)}px, ${(cursorState.y - 6).toFixed(1)}px, 0) scale(${cursorPress.toFixed(3)}) rotate(${cursorState.tilt.toFixed(2)}deg)`;
  } else {
    cursorEl.style.opacity = "0";
  }
  renderRipples(t, activeClicks);
};
