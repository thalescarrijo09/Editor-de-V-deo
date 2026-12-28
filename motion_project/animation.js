/* Deterministic 60fps 2.5D SaaS Motion-Graphics Engine for Sinal e Prazo.
 * Driven frame-by-frame via window.renderFrame(frameIdx, fps).
 * All UI target coordinates are loaded from calibrated ./assets/ui_coords.json.
 */

(function () {
  const clamp = (v, lo = 0, hi = 1) => (v < lo ? lo : v > hi ? hi : v);
  const lerp = (a, b, t) => a + (b - a) * t;

  // Physical damped spring curve (fast launch, subtle overshoot, crisp settle)
  function spring(t, stiffness = 7.2, freq = 1.35) {
    t = clamp(t);
    if (t === 0) return 0;
    if (t === 1) return 1;
    return 1 - Math.exp(-stiffness * t) * Math.cos(Math.PI * freq * t);
  }

  function easeOutCubic(t) {
    t = clamp(t);
    return 1 - Math.pow(1 - t, 3);
  }

  function easeInOutCubic(t) {
    t = clamp(t);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function formatBRL(val) {
    const fixed = val.toFixed(2).replace(".", ",");
    const parts = fixed.split(",");
    parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ".");
    return "R$ " + parts.join(",");
  }

  // Exact scene boundaries locked to Whisper + visual cuts (total 61.048s)
  const T = {
    S1_END: 10.70,
    S2_END: 23.27,
    S3_PULLBACK: 31.85,
    S3_END: 32.51,
    S4_END: 41.98,
    S5_END: 49.58,
    TOTAL: 61.048,
  };

  let COORDS = null;
  const $ = (id) => document.getElementById(id);

  function placePercent(el, box) {
    el.style.left = (box.nx0 * 100).toFixed(4) + "%";
    el.style.top = (box.ny0 * 100).toFixed(4) + "%";
    el.style.width = ((box.nx1 - box.nx0) * 100).toFixed(4) + "%";
    el.style.height = ((box.ny1 - box.ny0) * 100).toFixed(4) + "%";
  }

  function centerOfElement(el) {
    const r = el.getBoundingClientRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height };
  }

  function cubicBezierPt(p0, p1, p2, p3, u) {
    const m = 1 - u;
    return {
      x: m * m * m * p0.x + 3 * m * m * u * p1.x + 3 * m * u * u * p2.x + u * u * u * p3.x,
      y: m * m * m * p0.y + 3 * m * m * u * p1.y + 3 * m * u * u * p2.y + u * u * u * p3.y,
    };
  }

  function moveSmooth(from, to, p, arcY = -42) {
    const u = easeInOutCubic(p);
    const c1 = { x: lerp(from.x, to.x, 0.35), y: lerp(from.y, to.y, 0.35) + arcY };
    const c2 = { x: lerp(from.x, to.x, 0.70), y: lerp(from.y, to.y, 0.70) + arcY * 0.45 };
    const pt = cubicBezierPt(from, c1, c2, to, u);
    const ptNext = cubicBezierPt(from, c1, c2, to, clamp(u + 0.03));
    const vx = ptNext.x - pt.x;
    const tilt = clamp(vx * 0.25, -14, 14);
    return { x: pt.x, y: pt.y, tilt };
  }

  function renderCaption(el, t, tStart, tEnd, tiltDeg = -1.6) {
    if (t < tStart || t > tEnd) {
      el.style.opacity = "0";
      return;
    }
    const enterDur = 0.28;
    const exitDur = 0.24;
    let op = 1;
    let sc = 1;
    let dy = 0;
    if (t < tStart + enterDur) {
      const p = (t - tStart) / enterDur;
      sc = 0.72 + 0.28 * spring(p, 7.5, 1.45);
      op = easeOutCubic(clamp(p * 1.6));
      dy = (1 - easeOutCubic(p)) * 28;
    } else if (t > tEnd - exitDur) {
      const p = (t - (tEnd - exitDur)) / exitDur;
      sc = 1 - 0.14 * easeInOutCubic(p);
      op = 1 - easeInOutCubic(p);
      dy = -18 * easeInOutCubic(p);
    } else {
      dy = Math.sin((t - tStart) * 3.8) * 3;
    }
    el.style.opacity = op.toFixed(4);
    el.style.transform = `translate(-50%, -50%) translateY(${dy.toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${tiltDeg}deg)`;
  }

  function renderSideCaption(el, t, tStart, tEnd, tiltDeg = -1.4) {
    if (t < tStart || t > tEnd) {
      el.style.opacity = "0";
      el.style.transform = "translateX(40px) scale(0.86)";
      return;
    }
    const enterDur = 0.30;
    let sc = 1;
    let op = 1;
    let dx = 0;
    if (t < tStart + enterDur) {
      const p = (t - tStart) / enterDur;
      sc = 0.78 + 0.22 * spring(p, 7.2, 1.35);
      op = easeOutCubic(clamp(p * 1.5));
      dx = (1 - easeOutCubic(p)) * 55;
    } else if (t > tEnd - 0.25) {
      const p = (t - (tEnd - 0.25)) / 0.25;
      op = 1 - easeInOutCubic(p);
      dx = -24 * easeInOutCubic(p);
    }
    el.style.opacity = op.toFixed(4);
    el.style.transform = `translateX(${dx.toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${tiltDeg}deg)`;
  }

  function setGlowBox(el, active, color, radius = 12, pulseT = 0) {
    if (!active || active <= 0.01) {
      el.style.opacity = "0";
      return;
    }
    const pulse = 0.78 + 0.22 * Math.sin(pulseT * 10);
    el.style.opacity = clamp(active).toFixed(4);
    el.style.borderRadius = radius + "px";
    el.style.border = `3px solid ${color}`;
    el.style.boxShadow = `0 0 ${Math.round(22 * pulse)}px ${color}, inset 0 0 10px ${color}44`;
    el.style.transform = `scale(${(1 + 0.03 * active * pulse).toFixed(4)})`;
  }

  function showRipples(x, y, progress, color = "#E87A48", multi = false) {
    const rEls = [$("ripple-1"), $("ripple-2"), $("ripple-3")];
    rEls.forEach((r, idx) => {
      if (progress < 0 || (!multi && idx > 1)) {
        r.style.opacity = "0";
        return;
      }
      const delay = idx * 0.14;
      const p = (progress - delay) / (1 - delay);
      if (p <= 0 || p >= 1) {
        r.style.opacity = "0";
        return;
      }
      const size = 24 + easeOutCubic(p) * (multi ? 210 + idx * 55 : 130 + idx * 45);
      const op = (1 - p) * (idx === 0 ? 0.92 : 0.68);
      r.style.left = x.toFixed(1) + "px";
      r.style.top = y.toFixed(1) + "px";
      r.style.width = size.toFixed(1) + "px";
      r.style.height = size.toFixed(1) + "px";
      r.style.border = `${multi ? 5 : 4}px solid ${color}`;
      r.style.opacity = op.toFixed(4);
    });
  }

  function setCursor(x, y, { visible = true, tilt = 0, press = 0 } = {}) {
    const cur = $("svg-cursor");
    if (!visible) {
      cur.style.opacity = "0";
      return;
    }
    const sc = 1 - 0.16 * clamp(press);
    cur.style.opacity = "1";
    cur.style.transform = `translate(${(x - 7).toFixed(1)}px, ${(y - 5).toFixed(1)}px) rotate(${tilt.toFixed(1)}deg) scale(${sc.toFixed(4)})`;
  }

  // Initialize calibrated element geometries from ui_coords.json
  window.__initMotion = function (coords) {
    COORDS = coords;
    const c2 = COORDS.scene_02_pedidos;
    placePercent($("s2-hl-vencido"), c2.alert_vencido);
    placePercent($("s2-hl-vencendo"), c2.alert_vencendo);
    placePercent($("s2-hl-pendentes"), c2.alert_pendentes);
    placePercent($("s2-hl-etapas"), c2.btn_etapas);
    placePercent($("s2-hl-tab-painel"), c2.sidebar.tab_painel);
    placePercent($("s2-card-clinica"), c2.card_clinica);

    const c3 = COORDS.scene_03_produzindo;
    placePercent($("s3-hl-mariana"), c3.badge_vence_amanha);
    placePercent($("s3-hl-fernanda"), c3.badge_vencido);
    placePercent($("s3-hl-restante"), c3.badge_restante_160);
    $("s3-sparkle").style.left = (c3.badge_vence_amanha.nx1 * 100 - 2).toFixed(2) + "%";
    $("s3-sparkle").style.top = (c3.badge_vence_amanha.ny0 * 100 - 6).toFixed(2) + "%";

    const c4 = COORDS.scene_04_painel;
    [c4.kpi_entrou, c4.kpi_saiu, c4.kpi_saldo, c4.kpi_receber].forEach((kb, idx) => {
      placePercent($(`s4-kpi-${idx}`), kb);
    });
    placePercent($("s4-chart-mask-cover"), c4.chart_bars_region);
    placePercent($("s4-hl-bar"), c4.chart_tallest_bar);
    placePercent($("s4-hl-tab-clientes"), c4.sidebar.tab_clientes);

    const c5 = COORDS.scene_05_clientes;
    placePercent($("s5-hl-logo"), c5.sidebar.logo_badge);
    placePercent($("s5-hl-tab-clientes"), c5.sidebar.tab_clientes);
    placePercent($("s5-hl-tab-compras"), c5.sidebar.tab_compras);
    placePercent($("s5-hl-tab-estoque"), c5.sidebar.tab_estoque);
    c5.rows.forEach((rb, idx) => placePercent($(`s5-row-${idx}`), rb));
    // Position orbit center on top-left 'Ateliê Flor de Papel' badge
    const lb = c5.sidebar.logo_badge;
    $("s5-orbit-ring").style.left = (lb.ncx * 100).toFixed(3) + "%";
    $("s5-orbit-ring").style.top = (lb.ncy * 100).toFixed(3) + "%";
  };

  window.renderFrame = function (frameIdx, fps = 60) {
    const t = frameIdx / fps;

    // Drift subtle background dot-grid continuously
    $("bg-dots").style.transform = `translate(${(-t * 10 % 38).toFixed(2)}px, ${(-t * 6 % 38).toFixed(2)}px)`;
    $("whip-flash").style.opacity = "0";
    showRipples(0, 0, -1);
    setCursor(0, 0, { visible: false });

    // Hide all scenes & global bottom captions first
    for (let i = 1; i <= 6; i++) $(`scene-${i}`).classList.remove("active");
    ["cap-s2-1", "cap-s2-2", "cap-s2-3", "cap-s4-1", "cap-s4-2", "cap-s4-3", "cap-s5-1", "cap-s5-2"].forEach(
      (id) => ($(id).style.opacity = "0")
    );

    // =========================================================================
    // SCENE 1 (00:00.00 -> 10.70s): Kinetic Brand Open & Chaos Hook
    // =========================================================================
    if (t < T.S1_END) {
      $("scene-1").classList.add("active");
      const wrap = $("s1-wrap");
      const logo = $("s1-logo");
      const title = $("s1-title");
      const sub = $("s1-sub");
      const c1 = $("chaos-1");
      const c2 = $("chaos-2");
      const c3 = $("chaos-3");
      const pill = $("s1-coral-pill");

      // Logo spring-bounce + gentle breathing pulse
      const lp = spring(t / 0.72, 6.2, 1.5);
      const pulse = 1 + 0.022 * Math.sin(t * 3.4);
      logo.style.opacity = clamp(t / 0.22).toFixed(3);
      logo.style.transform = `translateY(${((1 - lp) * -60).toFixed(1)}px) scale(${(lp * pulse).toFixed(4)})`;

      const tp = spring((t - 0.35) / 0.65, 6.8, 1.35);
      title.style.opacity = clamp((t - 0.35) / 0.25).toFixed(3);
      title.style.transform = `translateY(${((1 - tp) * 32).toFixed(1)}px) scale(${(0.88 + 0.12 * tp).toFixed(4)})`;

      const sp = easeOutCubic((t - 0.85) / 0.55);
      sub.style.opacity = (sp * 0.92).toFixed(3);
      sub.style.transform = `translateY(${((1 - sp) * 20).toFixed(1)}px)`;

      // 3 Chaos micro-cards synced verbatim to Whisper timestamps: 3.36s, 4.90s, 6.02s
      const cards = [
        { el: c1, start: 3.32, tilt: -2.4, dx: 480, dy: -60 },
        { el: c2, start: 4.86, tilt: 1.9, dx: 0, dy: -40 },
        { el: c3, start: 5.98, tilt: -1.8, dx: -480, dy: -65 },
      ];
      // Magnetize collapse & zoom-whip explosion at 10.22 -> 10.70s!
      const magP = easeInOutCubic((t - 10.18) / 0.32);
      const whipP = easeInOutCubic((t - 10.46) / 0.24);

      cards.forEach((cfg, idx) => {
        if (t < cfg.start) {
          cfg.el.style.opacity = "0";
          return;
        }
        const cp = spring((t - cfg.start) / 0.55, 6.8, 1.55);
        const wobble = Math.sin((t - cfg.start) * 3.2 + idx * 1.9) * 2.1;
        const floatY = Math.cos((t - cfg.start) * 2.4 + idx) * 7.0;
        const mx = cfg.dx * magP;
        const my = cfg.dy * magP;
        const sc = (0.65 + 0.35 * cp) * (1 - 0.35 * magP) * (1 + 2.2 * whipP);
        const op = clamp((t - cfg.start) / 0.16) * (1 - whipP);
        cfg.el.style.opacity = op.toFixed(4);
        cfg.el.style.transform = `translate(${mx.toFixed(1)}px, ${(floatY + my + (1 - cp) * 45).toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${(cfg.tilt + wobble).toFixed(2)}deg)`;
      });

      // Bouncing coral pill at 9.10s ("quanto falta receber?")
      if (t < 9.05) {
        pill.style.opacity = "0";
      } else {
        const pp = spring((t - 9.05) / 0.52, 6.5, 1.6);
        const sc = (0.6 + 0.4 * pp) * (1 + 2.5 * whipP);
        const py = -120 * magP;
        pill.style.opacity = (clamp((t - 9.05) / 0.14) * (1 - whipP)).toFixed(4);
        pill.style.transform = `translate(-50%, -50%) translateY(${py.toFixed(1)}px) scale(${sc.toFixed(4)}) rotate(${(-1.8 * (1 - magP)).toFixed(2)}deg)`;
      }

      // Whole intro radial zoom-whip out into Scene 2
      if (whipP > 0) {
        wrap.style.transform = `scale(${(1 + whipP * 1.8).toFixed(3)})`;
        wrap.style.opacity = (1 - whipP).toFixed(3);
        $("whip-flash").style.opacity = (Math.sin(whipP * Math.PI) * 0.55).toFixed(3);
      } else {
        wrap.style.transform = "scale(1)";
        wrap.style.opacity = "1";
      }
      return;
    }

    // =========================================================================
    // SCENE 2 (10.70s -> 23.27s): Dynamic Kanban Board & Live Drag Interaction
    // (Also briefly reused at 31.85 -> 32.51s for Scene 3->4 sidebar 'Painel' click!)
    // =========================================================================
    if (t < T.S2_END || (t >= T.S3_PULLBACK && t < T.S3_END)) {
      $("scene-2").classList.add("active");
      const rig = $("s2-rig");
      const isPullback = t >= T.S3_PULLBACK;

      // Reset S2 highlights
      ["s2-hl-vencido", "s2-hl-vencendo", "s2-hl-pendentes", "s2-hl-etapas", "s2-hl-tab-painel"].forEach(
        (id) => ($(id).style.opacity = "0")
      );
      $("s2-card-clinica").style.transform = "translate(0px, 0px) scale(1) rotate(0deg)";
      $("s2-card-clinica").style.filter = "none";

      if (!isPullback) {
        const lt = t - T.S1_END;
        // Spring entry from slight isometric 2.5D tilt -> gentle ambient floating drift
        const ent = spring(lt / 0.85, 6.8, 1.3);
        const rx = lerp(9.5, 1.2, ent) + Math.sin(lt * 0.85) * 0.8;
        const ry = lerp(-9.0, 0.8, ent) + Math.cos(lt * 0.72) * 1.1;
        let sc = lerp(0.84, 1.0, ent);
        let tx = 0;
        let ty = lerp(45, 0, ent) + Math.sin(lt * 1.1) * 4;
        // Anticipation rack-zoom into Produzindo column on last 0.40s before Scene 3!
        if (t > T.S2_END - 0.40) {
          const zp = easeInOutCubic((t - (T.S2_END - 0.40)) / 0.40);
          sc = lerp(1.0, 1.32, zp);
          tx = lerp(0, 75, zp);
          ty = lerp(ty, -40, zp);
        }
        rig.style.opacity = clamp(lt / 0.22).toFixed(4);
        rig.style.transform = `translate(${tx.toFixed(1)}px, ${ty.toFixed(1)}px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) scale(${sc.toFixed(4)})`;

        // Measure live transformed target centers for 0.0px cursor accuracy!
        const pEntry = { x: 1840, y: 340 };
        const pVencido = centerOfElement($("s2-hl-vencido"));
        const pVencendo = centerOfElement($("s2-hl-vencendo"));
        const pPendentes = centerOfElement($("s2-hl-pendentes"));
        const pClinica = centerOfElement($("s2-card-clinica"));
        const pDragMid = { x: pClinica.x + 265, y: pClinica.y - 24 };
        const pEtapas = centerOfElement($("s2-hl-etapas"));

        let cPos = pEntry;
        let press = 0;
        let curVis = true;

        if (t < 11.45) {
          cPos = moveSmooth(pEntry, pVencido, (t - 10.90) / 0.55, -50);
          curVis = t >= 10.90;
        } else if (t < 12.35) {
          cPos = pVencido;
          setGlowBox($("s2-hl-vencido"), 1, "#DC2626", 999, t);
        } else if (t < 12.80) {
          cPos = moveSmooth(pVencido, pVencendo, (t - 12.35) / 0.45, -22);
        } else if (t < 13.45) {
          cPos = pVencendo;
          setGlowBox($("s2-hl-vencendo"), 1, "#F59E0B", 999, t);
        } else if (t < 13.85) {
          cPos = moveSmooth(pVencendo, pPendentes, (t - 13.45) / 0.40, -22);
        } else if (t < 14.45) {
          cPos = pPendentes;
          setGlowBox($("s2-hl-pendentes"), 1, "#8E2949", 999, t);
        } else if (t < 15.10) {
          cPos = moveSmooth(pPendentes, pClinica, (t - 14.45) / 0.65, -35);
        } else if (t < 15.45) {
          // Grab & lift Clínica Vida Plena!
          cPos = pClinica;
          press = 1;
          const lp = spring((t - 15.10) / 0.35, 7.5, 1.3);
          $("s2-card-clinica").style.transform = `translate(0px, ${(-8 * lp).toFixed(1)}px) scale(${(1 + 0.06 * lp).toFixed(4)}) rotate(${(-2.2 * lp).toFixed(2)}deg)`;
          $("s2-card-clinica").style.filter = `drop-shadow(0 ${Math.round(24 * lp)}px ${Math.round(32 * lp)}px rgba(17,45,52,0.34))`;
          showRipples(pClinica.x, pClinica.y, (t - 15.12) / 0.45, "#E87A48");
        } else if (t < 17.55) {
          // Smooth tactile drag rightward across Kanban board!
          const dp = easeInOutCubic((t - 15.45) / 2.10);
          cPos = { x: lerp(pClinica.x, pDragMid.x, dp), y: lerp(pClinica.y, pDragMid.y, dp), tilt: -4 };
          press = 1;
          const dxCard = (cPos.x - pClinica.x) / sc;
          const dyCard = (cPos.y - pClinica.y) / sc - 8;
          $("s2-card-clinica").style.transform = `translate(${dxCard.toFixed(1)}px, ${dyCard.toFixed(1)}px) scale(1.06) rotate(-2.2deg)`;
          $("s2-card-clinica").style.filter = "drop-shadow(0 26px 36px rgba(17,45,52,0.36))";
        } else if (t < 18.85) {
          // Smooth snap back into original Kanban slot
          const bp = easeInOutCubic((t - 17.55) / 1.30);
          cPos = { x: lerp(pDragMid.x, pClinica.x, bp), y: lerp(pDragMid.y, pClinica.y, bp), tilt: 3 * (1 - bp) };
          press = bp < 0.85 ? 1 : 0;
          const dxCard = (cPos.x - pClinica.x) / sc;
          const dyCard = (cPos.y - pClinica.y) / sc - 8 * (1 - bp);
          const scC = lerp(1.06, 1.0, bp);
          const rotC = lerp(-2.2, 0, bp);
          $("s2-card-clinica").style.transform = `translate(${dxCard.toFixed(1)}px, ${dyCard.toFixed(1)}px) scale(${scC.toFixed(4)}) rotate(${rotC.toFixed(2)}deg)`;
          $("s2-card-clinica").style.filter = `drop-shadow(0 ${Math.round(24 * (1 - bp))}px ${Math.round(32 * (1 - bp))}px rgba(17,45,52,0.30))`;
        } else if (t < 20.15) {
          cPos = moveSmooth(pClinica, pEtapas, (t - 18.85) / 1.30, -85);
        } else {
          // Hover & pulse ring on 'Etapas' ("do seu jeito de produzir")
          cPos = pEtapas;
          setGlowBox($("s2-hl-etapas"), 1, "#E87A48", 12, t);
          if (t >= 20.40 && t < 21.30) showRipples(pEtapas.x, pEtapas.y, (t - 20.40) / 0.90, "#E87A48");
        }
        setCursor(cPos.x, cPos.y, { visible: curVis, tilt: cPos.tilt || 0, press });

        // Scene 2 Playful Kinetic Captions
        renderCaption($("cap-s2-1"), t, 11.30, 14.25, -1.6);
        renderCaption($("cap-s2-2"), t, 14.55, 19.35, 1.3);
        renderCaption($("cap-s2-3"), t, 19.80, 23.05, -1.4);
      } else {
        // Scene 3->4 Pullback: Reveal burgundy sidebar, zip cursor to 'Painel', CLICK with ripple!
        const p = easeOutCubic((t - T.S3_PULLBACK) / 0.42);
        const sc = lerp(1.22, 1.0, p);
        rig.style.opacity = "1";
        rig.style.transform = `translate(${lerp(-60, 0, p).toFixed(1)}px, 0px) rotateY(${lerp(4, 0, p).toFixed(2)}deg) scale(${sc.toFixed(4)})`;
        const pPainel = centerOfElement($("s2-hl-tab-painel"));
        const pStart = { x: pPainel.x + 290, y: pPainel.y + 130 };
        const mp = clamp((t - T.S3_PULLBACK) / 0.44);
        const cPos = moveSmooth(pStart, pPainel, mp, -45);
        const isClick = t >= 32.30;
        setGlowBox($("s2-hl-tab-painel"), mp > 0.7 ? 1 : 0, "#FFFFFF", 10, t);
        if (isClick) showRipples(pPainel.x, pPainel.y, (t - 32.30) / 0.35, "#FAF6F0");
        setCursor(cPos.x, cPos.y, { visible: true, tilt: cPos.tilt || 0, press: isClick ? 1 : 0 });
      }
      return;
    }

    // =========================================================================
    // SCENE 3 (23.27s -> 31.85s): Elastic Camera Rack-Zoom on Deadline Alerts
    // =========================================================================
    if (t < T.S3_PULLBACK) {
      $("scene-3").classList.add("active");
      const lt = t - T.S2_END;
      const rig = $("s3-rig");
      const ent = spring(lt / 0.65, 6.8, 1.35);

      // Brief 2-oscillation alert micro-shake when hovering Fernanda's 'Vencido há 1 dia' (~27.45s)
      let shakeX = 0;
      if (t >= 27.45 && t <= 27.95) {
        const sp = (t - 27.45) / 0.50;
        shakeX = Math.sin(sp * Math.PI * 4) * 11 * (1 - sp);
      }
      const rx = 1.6 + Math.sin(lt * 0.9) * 0.9;
      const ry = 5.2 + Math.cos(lt * 0.8) * 1.1;
      const sc = lerp(0.76, 1.0, ent);
      rig.style.opacity = clamp(lt / 0.18).toFixed(4);
      rig.style.transform = `translate(${(shakeX + (1 - ent) * -45).toFixed(1)}px, ${(Math.sin(lt * 1.2) * 4).toFixed(1)}px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) scale(${sc.toFixed(4)})`;

      const pMariana = centerOfElement($("s3-hl-mariana"));
      const pFernanda = centerOfElement($("s3-hl-fernanda"));
      const pRestante = centerOfElement($("s3-hl-restante"));
      const pEntry = { x: pMariana.x + 280, y: pMariana.y + 120 };

      setGlowBox($("s3-hl-mariana"), 0, "#F59E0B");
      setGlowBox($("s3-hl-fernanda"), 0, "#DC2626");
      setGlowBox($("s3-hl-restante"), 0, "#DC2626");
      $("s3-sparkle").style.opacity = "0";

      let cPos = pEntry;
      if (t < 24.10) {
        cPos = moveSmooth(pEntry, pMariana, (t - 23.45) / 0.65, -40);
      } else if (t < 26.35) {
        cPos = pMariana;
        setGlowBox($("s3-hl-mariana"), 1, "#F59E0B", 999, t);
        const spk = 0.55 + 0.45 * Math.sin((t - 24.1) * 8);
        $("s3-sparkle").style.opacity = spk.toFixed(3);
        $("s3-sparkle").style.transform = `scale(${(0.85 + 0.25 * spk).toFixed(3)}) rotate(${((t - 24.1) * 35).toFixed(1)}deg)`;
        if (t >= 24.15 && t < 25.05) showRipples(pMariana.x, pMariana.y, (t - 24.15) / 0.90, "#F59E0B");
      } else if (t < 27.30) {
        cPos = moveSmooth(pMariana, pFernanda, (t - 26.35) / 0.95, -35);
      } else if (t < 29.35) {
        cPos = pFernanda;
        setGlowBox($("s3-hl-fernanda"), 1, "#DC2626", 999, t);
        setGlowBox($("s3-hl-restante"), 0.85, "#DC2626", 999, t + 0.4);
        if (t >= 27.45 && t < 28.30) showRipples(pFernanda.x, pFernanda.y, (t - 27.45) / 0.85, "#DC2626");
      } else {
        cPos = moveSmooth(pFernanda, pRestante, (t - 29.35) / 0.55, -15);
        setGlowBox($("s3-hl-fernanda"), 0.9, "#DC2626", 999, t);
        setGlowBox($("s3-hl-restante"), 1.0, "#DC2626", 999, t);
      }
      setCursor(cPos.x, cPos.y, { visible: t >= 23.45, tilt: cPos.tilt || 0 });

      // Right-column playful kinetic captions (ZERO overlap!)
      renderSideCaption($("s3-cap-1"), t, 23.60, 31.85, -1.6);
      renderSideCaption($("s3-cap-2"), t, 28.60, 31.85, 1.1);
      renderSideCaption($("s3-cap-3"), t, 30.55, 31.85, -1.4);

      // Animated coral SVG underline swoosh under "pelo sistema" (29.25 -> 30.25s)
      const swP = easeOutCubic((t - 29.25) / 0.75);
      $("s3-swoosh-path").style.strokeDashoffset = (280 * (1 - swP)).toFixed(1);
      return;
    }

    // =========================================================================
    // SCENE 4 (32.51s -> 41.98s): Animated Financial Dashboard & KPI Counters
    // =========================================================================
    if (t < T.S4_END) {
      $("scene-4").classList.add("active");
      const lt = t - T.S3_END;
      const rig = $("s4-rig");

      // Snappy horizontal slide-in + gentle 2.5D ambient float
      const ent = spring(lt / 0.65, 7.0, 1.25);
      const tx = (1 - ent) * 140;
      const rx = 1.0 + Math.sin(lt * 0.85) * 0.7;
      const ry = -1.2 + Math.cos(lt * 0.75) * 1.0;
      rig.style.opacity = clamp(lt / 0.16).toFixed(4);
      rig.style.transform = `translate(${tx.toFixed(1)}px, ${(Math.sin(lt * 1.1) * 4).toFixed(1)}px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

      // Sequential spring-pop & rolling BRL KPI counters synced to narrator:
      // 34.1s Entrou (1595), 35.3s Saiu (305), 36.4s Saldo (1290), 38.0s A receber (935)
      const kpis = [
        { id: 0, start: 33.85, target: 1595.0, accent: "#16794C" },
        { id: 1, start: 35.15, target: 305.0, accent: "#C0392B" },
        { id: 2, start: 36.25, target: 1290.0, accent: "#1D4ED8" },
        { id: 3, start: 37.85, target: 935.0, accent: "#8E2949" },
      ];
      kpis.forEach((k) => {
        const box = $(`s4-kpi-${k.id}`);
        const valEl = $(`s4-kpi-val-${k.id}`);
        if (t < k.start) {
          box.style.opacity = "0";
          return;
        }
        const p = clamp((t - k.start) / 0.85);
        const sp = spring((t - k.start) / 0.42, 7.2, 1.45);
        const curVal = k.target * easeOutCubic(p);
        valEl.textContent = formatBRL(curVal);
        box.style.opacity = "1";
        box.style.transform = `scale(${(0.92 + 0.08 * sp).toFixed(4)})`;
        const glowA = p < 1 ? 0.85 : Math.max(0, 1 - (t - (k.start + 0.85)) / 0.6);
        box.style.boxShadow = glowA > 0.02 ? `0 8px 26px ${k.accent}44, 0 0 0 2.5px ${k.accent}` : "none";
      });

      // Elastic bottom-to-top clip-path reveal of 6-month bar chart (35.0 -> 37.2s)
      const chP = spring((t - 35.0) / 1.35, 6.2, 1.55);
      const coverPct = clamp(1 - chP, 0, 1) * 100;
      $("s4-chart-mask-cover").style.clipPath = `inset(0% 0% ${(100 - coverPct).toFixed(1)}% 0%)`;

      // Cursor sweeps across top KPI row -> hovers tallest bar -> clicks 'Clientes' tab at 41.78s!
      const pK0 = centerOfElement($("s4-kpi-0"));
      const pK3 = centerOfElement($("s4-kpi-3"));
      const pBar = centerOfElement($("s4-hl-bar"));
      const pCli = centerOfElement($("s4-hl-tab-clientes"));

      setGlowBox($("s4-hl-bar"), 0, "#8E2949");
      setGlowBox($("s4-hl-tab-clientes"), 0, "#FFFFFF");
      $("s4-chart-tooltip").style.opacity = "0";

      let cPos = pK0;
      let press = 0;
      if (t < 38.40) {
        cPos = moveSmooth(pK0, pK3, (t - 34.0) / 4.40, -18);
      } else if (t < 39.25) {
        cPos = moveSmooth(pK3, pBar, (t - 38.40) / 0.85, 50);
      } else if (t < 41.10) {
        cPos = pBar;
        setGlowBox($("s4-hl-bar"), 1, "#E87A48", 6, t);
        const ttEl = $("s4-chart-tooltip");
        const c4b = COORDS.scene_04_painel.chart_tallest_bar;
        ttEl.style.left = (c4b.ncx * 100).toFixed(2) + "%";
        ttEl.style.top = (c4b.ny0 * 100 - 2.5).toFixed(2) + "%";
        const tp = spring((t - 39.25) / 0.35, 7.2, 1.4);
        ttEl.style.opacity = clamp((t - 39.25) / 0.15).toFixed(3);
        ttEl.style.transform = `translate(-50%, -100%) scale(${(0.75 + 0.25 * tp).toFixed(4)})`;
      } else {
        // Zip down to 'Clientes' sidebar tab & click at 41.76s!
        const mp = clamp((t - 41.10) / 0.62);
        cPos = moveSmooth(pBar, pCli, mp, 35);
        setGlowBox($("s4-hl-tab-clientes"), mp > 0.65 ? 1 : 0, "#FFFFFF", 10, t);
        if (t >= 41.74) {
          press = 1;
          showRipples(pCli.x, pCli.y, (t - 41.74) / 0.32, "#FAF6F0");
        }
      }
      setCursor(cPos.x, cPos.y, { visible: t >= 33.40, tilt: cPos.tilt || 0, press });

      // Scene 4 Kinetic Captions + animated crossed-out notebook SVG
      renderCaption($("cap-s4-1"), t, 33.20, 37.35, -1.5);
      renderCaption($("cap-s4-2"), t, 37.55, 40.15, 1.5);
      renderCaption($("cap-s4-3"), t, 40.30, 41.88, -1.8);
      const crP = easeOutCubic((t - 40.55) / 0.45);
      $("s4-cross-line").style.strokeDashoffset = (34 * (1 - crP)).toFixed(1);
      return;
    }

    // =========================================================================
    // SCENE 5 (41.98s -> 49.58s): Brand Customization & Multi-Tab Surfing
    // =========================================================================
    if (t < T.S5_END) {
      $("scene-5").classList.add("active");
      const lt = t - T.S4_END;
      const rig = $("s5-rig");

      // Crisp vertical slide-up entrance + subtle 2.5D drift
      const ent = spring(lt / 0.60, 7.2, 1.25);
      const ty = (1 - ent) * 110 + Math.sin(lt * 1.1) * 4;
      const rx = 1.2 + Math.sin(lt * 0.9) * 0.7;
      let ry = 1.0 + Math.cos(lt * 0.8) * 1.0;

      // Start 3D card-flip out on final 0.32s into Scene 6!
      if (t > T.S5_END - 0.32) {
        const fp = easeInOutCubic((t - (T.S5_END - 0.32)) / 0.32);
        ry = lerp(ry, 90, fp);
        rig.style.opacity = (1 - fp * 0.5).toFixed(3);
      } else {
        rig.style.opacity = clamp(lt / 0.16).toFixed(4);
      }
      rig.style.transform = `translate(0px, ${ty.toFixed(1)}px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;

      // Orbiting 3-color swatch ring around 'Ateliê Flor de Papel' logo badge (42.55 -> 45.85s)
      const orb = $("s5-orbit-ring");
      if (t >= 42.55 && t <= 45.90) {
        const oa = clamp((t - 42.55) / 0.25) * clamp((45.90 - t) / 0.30);
        orb.style.opacity = oa.toFixed(3);
        setGlowBox($("s5-hl-logo"), oa, "#E87A48", 12, t);
        const rxO = 82;
        const ryO = 20;
        for (let i = 0; i < 3; i++) {
          const ang = (t - 42.55) * 3.2 + (i * Math.PI * 2) / 3;
          const sw = $(`s5-sw-${i}`);
          sw.style.left = (Math.cos(ang) * rxO).toFixed(1) + "px";
          sw.style.top = (Math.sin(ang) * ryO).toFixed(1) + "px";
        }
      } else {
        orb.style.opacity = "0";
        setGlowBox($("s5-hl-logo"), 0, "#E87A48");
      }

      // Multi-tab sidebar surfing: Clientes (46.0) -> Compras (46.9) -> Estoque (47.6) + client row wave!
      const pLogo = centerOfElement($("s5-hl-logo"));
      const pCli = centerOfElement($("s5-hl-tab-clientes"));
      const pCom = centerOfElement($("s5-hl-tab-compras"));
      const pEst = centerOfElement($("s5-hl-tab-estoque"));

      setGlowBox($("s5-hl-tab-clientes"), 0, "#FAF6F0");
      setGlowBox($("s5-hl-tab-compras"), 0, "#FAF6F0");
      setGlowBox($("s5-hl-tab-estoque"), 0, "#FAF6F0");
      for (let i = 0; i < 6; i++) $(`s5-row-${i}`).style.opacity = "0";

      let cPos = pLogo;
      if (t < 45.45) {
        cPos = moveSmooth({ x: pLogo.x + 210, y: pLogo.y + 80 }, pLogo, (t - 42.45) / 0.75, -25);
      } else if (t < 46.10) {
        cPos = moveSmooth(pLogo, pCli, (t - 45.45) / 0.65, 25);
      } else if (t < 46.75) {
        cPos = pCli;
        setGlowBox($("s5-hl-tab-clientes"), 1, "#FAF6F0", 10, t);
      } else if (t < 47.15) {
        cPos = moveSmooth(pCli, pCom, (t - 46.75) / 0.40, 18);
      } else if (t < 47.55) {
        cPos = pCom;
        setGlowBox($("s5-hl-tab-compras"), 1, "#FAF6F0", 10, t);
      } else if (t < 47.95) {
        cPos = moveSmooth(pCom, pEst, (t - 47.55) / 0.40, 14);
      } else {
        cPos = pEst;
        setGlowBox($("s5-hl-tab-estoque"), 1, "#FAF6F0", 10, t);
      }

      // Subtle cascading luminous wave across the 6 client rows (46.0 -> 49.2s)
      if (t >= 46.0) {
        for (let i = 0; i < 6; i++) {
          const rs = 46.1 + i * 0.28;
          const rp = (t - rs) / 0.90;
          if (rp > 0 && rp < 1) {
            const wa = Math.sin(rp * Math.PI) * 0.75;
            const rEl = $(`s5-row-${i}`);
            rEl.style.opacity = wa.toFixed(3);
            rEl.style.border = "2.5px solid #8E2949";
            rEl.style.boxShadow = "0 0 18px rgba(142, 41, 73, 0.28)";
          }
        }
      }
      setCursor(cPos.x, cPos.y, { visible: t >= 42.45 && t < T.S5_END - 0.25, tilt: cPos.tilt || 0 });

      renderCaption($("cap-s5-1"), t, 42.45, 45.75, -1.5);
      renderCaption($("cap-s5-2"), t, 46.00, 49.25, 1.3);
      return;
    }

    // =========================================================================
    // SCENE 6 (49.58s -> 61.05s): 3D Flip Motion End Card & CTA Click
    // =========================================================================
    $("scene-6").classList.add("active");
    const lt = t - T.S5_END;
    const content = $("s6-content");

    // 3D perspective flip-in (-90deg -> 0deg) + petrol-teal radial wipe!
    const flipP = spring(lt / 0.65, 6.8, 1.15);
    const wipeR = easeOutCubic(clamp(lt / 0.55)) * 145;
    $("s6-radial-wipe").style.clipPath = `circle(${wipeR.toFixed(1)}% at 50% 50%)`;
    $("s6-grid").style.transform = `translate(${(-lt * 10 % 42).toFixed(2)}px, ${(-lt * 6 % 42).toFixed(2)}px)`;
    content.style.transform = `rotateY(${lerp(-85, 0, clamp(flipP, 0, 1.04)).toFixed(2)}deg)`;

    // 1. Logo bounce (49.70s)
    const lp6 = spring((t - 49.70) / 0.62, 6.2, 1.5);
    $("s6-logo").style.opacity = clamp((t - 49.70) / 0.18).toFixed(3);
    $("s6-logo").style.transform = `scale(${(0.5 + 0.5 * lp6).toFixed(4)})`;

    // 2. Pulsing urgency pill: "3 VAGAS DE LOJA FUNDADORA" (50.00s)
    const up = spring((t - 50.00) / 0.55, 6.8, 1.5);
    const uPulse = 1 + 0.028 * Math.sin((t - 50.0) * 5.2);
    $("s6-urgency").style.opacity = clamp((t - 50.00) / 0.18).toFixed(3);
    $("s6-urgency").style.transform = `scale(${(up * uPulse).toFixed(4)})`;

    // 3. Side-by-side cream pricing cards: R$ 197 (52.45s) & R$ 67/mês (55.45s)
    const p1 = spring((t - 52.45) / 0.58, 6.8, 1.4);
    $("s6-card-1").style.opacity = clamp((t - 52.45) / 0.16).toFixed(3);
    $("s6-card-1").style.transform = `translateY(${((1 - p1) * 44).toFixed(1)}px) scale(${(0.84 + 0.16 * p1).toFixed(4)})`;

    const p2 = spring((t - 55.45) / 0.58, 6.8, 1.4);
    $("s6-card-2").style.opacity = clamp((t - 55.45) / 0.16).toFixed(3);
    $("s6-card-2").style.transform = `translateY(${((1 - p2) * 44).toFixed(1)}px) scale(${(0.84 + 0.16 * p2).toFixed(4)})`;

    // 4. Normal price anchor + animated coral SVG diagonal strikethrough (56.45 -> 57.50s)
    const ap = easeOutCubic((t - 56.35) / 0.35);
    $("s6-anchor-wrap").style.opacity = ap.toFixed(3);
    const stP = easeOutCubic((t - 56.75) / 0.55);
    $("s6-strike-path").style.strokeDashoffset = (580 * (1 - stP)).toFixed(1);

    // 5. Friendly callout line (57.75s)
    const qp = easeOutCubic((t - 57.72) / 0.40);
    $("s6-question").style.opacity = qp.toFixed(3);
    $("s6-question").style.transform = `translateY(${((1 - qp) * 18).toFixed(1)}px)`;

    // 6. Glowing coral CTA pill "sinaleprazo.com.br" (58.35s) + final cursor click rebound!
    const bp = spring((t - 58.35) / 0.58, 6.5, 1.45);
    let btnScale = 0.7 + 0.3 * bp;
    if (t >= 60.12 && t <= 60.58) {
      const cp = (t - 60.12) / 0.46;
      btnScale = cp < 0.30 ? lerp(1.0, 0.91, cp / 0.30) : lerp(0.91, 1.05, spring((cp - 0.30) / 0.70, 7.0, 1.5));
    }
    $("s6-cta-btn").style.opacity = clamp((t - 58.35) / 0.18).toFixed(3);
    $("s6-cta-btn").style.transform = `scale(${btnScale.toFixed(4)})`;

    // Final 1.5s cursor glide onto "sinaleprazo.com.br" & celebratory multi-ring click burst at 60.12s!
    if (t >= 59.35) {
      const pCta = centerOfElement($("s6-cta-btn"));
      const pStart = { x: pCta.x + 360, y: pCta.y + 165 };
      const mp = clamp((t - 59.35) / 0.72);
      const cPos = moveSmooth(pStart, pCta, mp, -50);
      const press = t >= 60.12 && t <= 60.28 ? 1 : 0;
      if (t >= 60.12) {
        showRipples(pCta.x, pCta.y, (t - 60.12) / 0.85, "#FAF6F0", true);
      }
      setCursor(cPos.x, cPos.y, { visible: true, tilt: cPos.tilt || 0, press });
    }
  };
})();
