/* OpenGTO-Hero - client temps reel (aucune dependance). */
(() => {
  "use strict";

  const RANKS = "AKQJT98765432";
  const SUIT_SYM = { h: "♥", d: "♦", c: "♣", s: "♠" };
  const COLORS = { raise: "#e5484d", call: "#30a46c", fold: "#3b6fe0" };
  const $ = (id) => document.getElementById(id);

  const ui = {
    state: null, config: null, positions: { 6: [], 8: [] }, stats: {},
    overlay: false, fourColor: false, selecting: false, matrixCells: {},
  };
  try { ui.fourColor = localStorage.getItem("ogh.4c") === "1"; } catch (e) { /* stockage indisponible */ }
  try { ui.overlay = localStorage.getItem("ogh.overlay") === "1"; } catch (e) { /* idem */ }

  // ------------------------------------------------------------------ WebSocket
  let ws = null, retry = 500;
  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    ws.onopen = () => {
      retry = 500;
      setPill("pill-ws", "Connecté", true);
      send({ overlay: ui.overlay });
    };
    ws.onclose = () => {
      setPill("pill-ws", "Reconnexion…", false);
      setTimeout(connect, retry);
      retry = Math.min(retry * 2, 5000);
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "frame") onFrame(msg);
      else if (msg.type === "state") onState(msg.state);
      else if (msg.type === "stats") onStats(msg.stats);
      else if (msg.type === "error") toast(typeof msg.error === "string" ? msg.error : JSON.stringify(msg.error));
    };
  }
  function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }
  function sendConfig(patch) { send({ config: patch }); }

  function setPill(id, text, on) {
    const el = $(id);
    el.classList.toggle("on", !!on);
    const span = el.querySelector("span");
    (span || el).textContent = text;
  }

  // ------------------------------------------------------------------ flux video
  const img = $("stream");
  let pendingFrame = null, drawing = false;
  function onFrame(msg) {
    // Une seule image en vol : si le navigateur decode plus lentement que le
    // flux, on saute des frames au lieu d'accumuler du retard.
    pendingFrame = msg.image;
    if (!drawing) paintFrame();
  }
  function paintFrame() {
    if (!pendingFrame) { drawing = false; return; }
    drawing = true;
    const data = pendingFrame; pendingFrame = null;
    img.onload = () => requestAnimationFrame(paintFrame);
    img.onerror = () => { drawing = false; };
    img.src = "data:image/jpeg;base64," + data;
    $("stream-empty").classList.add("hidden");
  }

  function onStats(s) {
    ui.stats = s;
    $("pill-fps").textContent = `${s.capture_fps ?? "—"} fps`;
    $("pill-hz").textContent = `${s.analysis_hz ?? "—"} Hz`;
    const ms = s.last_analysis_ms != null ? `${Math.round(s.last_analysis_ms)}+${Math.round(s.last_solver_ms || 0)} ms` : "— ms";
    $("pill-ms").textContent = ms;
    $("pill-src").textContent = s.source || "—";
    $("btn-snap").textContent = s.saved ? `Capture (${s.saved})` : "Capture";
    if (s.last_saved) $("btn-snap").title = `Dernière image : ${s.last_saved}`;
    // Pourquoi la derniere image n'a pas ete gardee (fenetre trop petite, carte non lue...)
    $("save-info").textContent = s.save_skip
      ? `Image non gardée : ${s.save_skip}`
      : (s.saved ? `${s.saved} image(s) enregistrée(s) · dernière : ${s.last_saved}` : "Seules les images bien lues sont gardées (fenêtre ≥ 900 px, feutre et cartes lus).");
    const al = $("alert");
    if (s.error) { al.textContent = "Capture : " + s.error; al.classList.remove("hidden"); }
    else al.classList.add("hidden");
  }

  // ------------------------------------------------------------------ etat
  function onState(st) {
    if (!st || st.status !== "ok") return;
    ui.state = st;
    if (st.config) { ui.config = st.config; syncControls(); }
    const v = st.vision || {}, g = st.gto || {};
    renderVisionLine(v);
    renderMatrix(g);
    renderAction(g, v);
    renderTable(v, g);
  }

  function renderVisionLine(v) {
    const cards = (a) => (a && a.length ? a.map((c) => c || "??").join(" ") : "—");
    $("vision-line").textContent =
      `Board ${cards(v.raw_board || v.board)} · Héros ${cards(v.raw_hero || v.hero)} · ` +
      `Pot ${v.pot != null ? v.pot.toFixed(2).replace(".", ",") + " €" : "?"} · Adversaires ${v.opponents ?? 0} · ${v.street || "—"}` +
      (v.analysis_ms != null ? ` · ${Math.round(v.analysis_ms)} ms` : "");
  }

  // ------------------------------------------------------------------ matrice 13x13
  function handAt(i, j) {
    if (i === j) return RANKS[i] + RANKS[j];
    return i < j ? RANKS[i] + RANKS[j] + "s" : RANKS[j] + RANKS[i] + "o";
  }
  function buildMatrix() {
    const m = $("matrix");
    m.innerHTML = "";
    for (let i = 0; i < 13; i++) {
      for (let j = 0; j < 13; j++) {
        const h = handAt(i, j);
        const d = document.createElement("div");
        d.className = "mc";
        d.dataset.h = h;
        d.innerHTML = `<span class="h">${h}</span><span class="p"></span>`;
        d.addEventListener("mouseenter", () => showCell(h));
        m.appendChild(d);
        ui.matrixCells[h] = d;
      }
    }
    m.addEventListener("mouseleave", () => showCell(null));
  }
  function cellBg(f) {
    const r = f[0] * 100, c = f[1] * 100;
    return `linear-gradient(90deg, ${COLORS.raise} 0 ${r}%, ${COLORS.call} ${r}% ${r + c}%, ${COLORS.fold} ${r + c}% 100%)`;
  }
  function renderMatrix(g) {
    const mx = g.matrix || {}, labels = g.matrix_labels || {};
    $("lg-raise").textContent = labels.raise || "Raise";
    $("lg-call").textContent = labels.call || "Call";
    $("lg-fold").textContent = labels.fold || "Fold";
    $("spot-label").textContent = (g.spot && g.spot.label) || "—";
    $("spot-note").textContent = (g.spot && g.spot.note) || (g.equity_label ? `Équité ${g.equity_label}` : "");
    for (const h in ui.matrixCells) {
      const el = ui.matrixCells[h], f = mx[h];
      el.classList.toggle("hero", h === g.hand_class);
      const p = el.querySelector(".p");
      if (!f) {
        el.classList.add("na");
        el.style.background = "";
        p.textContent = "";
        continue;
      }
      el.classList.remove("na");
      el.style.background = cellBg(f);
      // pourcentage de l'action agressive, utile quand la case est mixte
      p.textContent = f[0] > 0.005 && f[0] < 0.995 ? Math.round(f[0] * 100) : "";
    }
    if (ui.hoverHand) showCell(ui.hoverHand);
  }
  function showCell(h) {
    ui.hoverHand = h;
    const info = $("cell-info");
    const g = (ui.state && ui.state.gto) || {};
    if (!h) {
      const hc = g.hand_class;
      if (hc && g.matrix && g.matrix[hc]) return showCellText(hc, g.matrix[hc], g.matrix_labels);
      info.textContent = "Survolez une main";
      return;
    }
    const f = g.matrix && g.matrix[h];
    if (!f) { info.textContent = `${h} : impossible sur ce board`; return; }
    showCellText(h, f, g.matrix_labels);
  }
  function showCellText(h, f, labels) {
    labels = labels || {};
    const pct = (x) => `${Math.round(x * 100)}%`;
    $("cell-info").innerHTML =
      `<b>${h}</b> &nbsp; <span style="color:${COLORS.raise}">${labels.raise || "Raise"} ${pct(f[0])}</span> · ` +
      `<span style="color:${COLORS.call}">${labels.call || "Call"} ${pct(f[1])}</span> · ` +
      `<span style="color:#86a8f5">${labels.fold || "Fold"} ${pct(f[2])}</span>`;
  }

  // ------------------------------------------------------------------ cartes
  function cardEl(code, mini) {
    const d = document.createElement("div");
    if (!code) { d.className = "pcard back" + (mini ? " mini" : ""); return d; }
    const r = code[0] === "1" ? "T" : code[0];
    const s = code[code.length - 1].toLowerCase();
    let tone = "";
    if (s === "h") tone = "red";
    else if (s === "d") tone = ui.fourColor ? "blue" : "red";
    else if (s === "c") tone = ui.fourColor ? "green" : "";
    d.className = `pcard ${tone}` + (mini ? " mini" : "");
    d.innerHTML = `<span class="r">${r === "T" ? "10" : r}</span><span class="s">${SUIT_SYM[s] || "?"}</span>`;
    d.setAttribute("aria-label", code);
    return d;
  }
  function suitColor(s) {
    if (s === "h") return "#d92b3a";
    if (s === "d") return ui.fourColor ? "#1d63d8" : "#d92b3a";
    if (s === "c") return ui.fourColor ? "#148a45" : "#111";
    return "#111";
  }

  // ------------------------------------------------------------------ action
  function renderAction(g, v) {
    const hc = $("hero-cards");
    hc.innerHTML = "";
    // Cartes lues par la vision si le solver n'a rien renvoye (mode direct verrouille).
    const seen = v && v.hero && v.hero.length === 2 && v.hero.every(Boolean) ? v.hero : null;
    const hero = g.hero_cards && g.hero_cards.length === 2 ? g.hero_cards : (seen || [null, null]);
    hero.forEach((c) => hc.appendChild(cardEl(c)));
    $("hand-class").textContent = g.hand_class || "—";
    // Rang de la main (paire, full...) : calcule a chaque street par le serveur.
    const hr = v && v.hand_rank;
    $("hand-rank").textContent = hr ? hr.detail : "—";
    const extra = hr ? (hr.board_plays ? ["le board joue"] : []).concat(hr.draws || []) : [];
    $("hand-made").textContent = hr ? extra.join(" · ") : (g.message || "");

    const prim = $("primary");
    prim.className = "primary";
    const p = g.primary;
    if (p) {
      prim.classList.add(p.id);
      const ev = p.ev != null ? `EV ${p.ev >= 0 ? "+" : ""}${p.ev.toFixed(2)} BB` : "";
      const size = p.size_pct != null && p.id === "raise" ? ` · ${p.size_pct}% du pot` : "";
      prim.innerHTML = `<div class="primary-label">${p.label}</div>` +
        `<div class="primary-sub muted">${Math.round(p.freq * 100)}% de fréquence${size}${ev ? " · " + ev : ""}</div>`;
    } else if (g.live_locked) {
      prim.innerHTML = `<div class="primary-label">MODE REVUE</div>` +
        `<div class="primary-sub muted">Vision en direct active. La décision se calcule sur une capture, après la main : ` +
        `<code>python run.py --image capture.png</code></div>`;
    } else {
      prim.innerHTML = `<div class="primary-label">EN ATTENTE</div><div class="primary-sub muted">${g.message || "Aucune main détectée"}</div>`;
    }

    const box = $("actions");
    box.innerHTML = "";
    (g.actions || []).forEach((a) => {
      const row = document.createElement("div");
      row.className = "arow";
      const ev = a.ev != null ? `EV ${a.ev >= 0 ? "+" : ""}${a.ev.toFixed(2)}` : "";
      row.innerHTML = `<span class="lab" style="color:${COLORS[a.id]}">${a.label}</span>` +
        `<span class="val">${Math.round(a.freq * 100)}%${ev ? " · " + ev : ""}</span>` +
        `<span class="bar"><i style="width:${(a.freq * 100).toFixed(1)}%;background:${COLORS[a.id]}"></i></span>`;
      box.appendChild(row);
    });

    $("k-eq").textContent = g.equity != null ? `${(g.equity * 100).toFixed(1)}%` : "—";
    $("k-eq-l").textContent = g.equity_label || "";
    $("k-pot").textContent = g.pot_bb != null ? `${g.pot_bb} BB` : "—";
    $("k-street").textContent = g.street || "";
    $("k-odds").textContent = g.pot_odds != null ? `${(g.pot_odds * 100).toFixed(0)}%` : "—";
    $("summary").textContent = g.summary || "—";
  }

  // ------------------------------------------------------------------ table SVG
  const NS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function renderTable(v, g) {
    const svg = $("table-svg");
    svg.innerHTML = "";
    const cfg = ui.config || {};
    const size = Number(cfg.table_size || 6);
    const order = ui.positions[size] || [];
    const heroPos = cfg.hero_position || "BTN";
    const hIdx = Math.max(0, order.indexOf(heroPos));
    const CX = 300, CY = 165, RX = 230, RY = 118;
    // Angles reels des 6 sieges Betclic (depuis SEAT_ANCHORS du module vision,
    // autour du centre du feutre) : heros en bas, gauche, haut gauche, haut,
    // haut droite, droite. Des angles reguliers placaient mal les sieges
    // lateraux et rattachaient les dos de cartes au mauvais joueur.
    const SEAT_DEG = [98, 177, 239, 270, 300, 3];
    const seatAngle = (k) => order.length === 6 ? (SEAT_DEG[k] * Math.PI) / 180
                                                : Math.PI / 2 + (k * 2 * Math.PI) / order.length;

    const defs = svgEl("defs", {});
    const grad = svgEl("radialGradient", { id: "felt", cx: "50%", cy: "45%", r: "65%" });
    grad.appendChild(svgEl("stop", { offset: "0%", "stop-color": "#1f6b4a" }));
    grad.appendChild(svgEl("stop", { offset: "100%", "stop-color": "#0d3a28" }));
    defs.appendChild(grad);
    svg.appendChild(defs);
    svg.appendChild(svgEl("ellipse", { cx: CX, cy: CY, rx: RX + 16, ry: RY + 16, fill: "#2a1f17", stroke: "#3b2d22", "stroke-width": 2 }));
    svg.appendChild(svgEl("ellipse", { cx: CX, cy: CY, rx: RX, ry: RY, fill: "url(#felt)", stroke: "#2f8a61", "stroke-width": 1.5 }));

    // Sieges actifs : angle de chaque dos de cartes detecte autour du centre du feutre.
    const active = new Set();
    const hasVision = v && v.felt && v.image_size;
    if (hasVision) {
      const [fx, fy, fw, fh] = v.felt;
      const ccx = fx + fw / 2, ccy = fy + fh / 2;
      (v.opponent_boxes || []).forEach((b) => {
        const bx = b[0] + b[2] / 2, by = b[1] + b[3] / 2;
        const ang = Math.atan2((by - ccy) / fh, (bx - ccx) / fw);
        let best = -1, bestD = 1e9;
        for (let k = 1; k < order.length; k++) {
          const a = seatAngle(k);
          let d = Math.abs(Math.atan2(Math.sin(ang - a), Math.cos(ang - a)));
          if (d < bestD && !active.has(k)) { bestD = d; best = k; }
        }
        if (best > 0) active.add(best);
      });
    }

    // Positions lues sur la table (bouton donneur) : siege par siege, sieges
    // vides compris. Sinon, rotation theorique a partir de la position du heros.
    const seatInfo = v && v.seats && v.seats.some((s) => s.position) && v.seats.length === order.length ? v.seats : null;
    order.forEach((_, k) => {
      const pos = seatInfo ? (seatInfo[k].position || (seatInfo[k].occupied ? "?" : "vide"))
                           : order[(hIdx + k) % order.length];
      const a = seatAngle(k);
      const sx = CX + (RX + 4) * Math.cos(a), sy = CY + (RY + 4) * Math.sin(a);
      const isHero = k === 0;
      const live = isHero || !hasVision || active.has(k);
      const g1 = svgEl("g", { opacity: live ? 1 : 0.38 });
      g1.appendChild(svgEl("rect", {
        x: sx - 40, y: sy - 19, width: 80, height: 38, rx: 10,
        fill: isHero ? "rgba(245,197,66,.16)" : "#1a1f29",
        stroke: isHero ? "#f5c542" : (live && hasVision ? "#e5484d" : "#323b4b"), "stroke-width": isHero ? 2 : 1.3,
      }));
      g1.appendChild(svgEl("text", { x: sx, y: sy - 2, "text-anchor": "middle", class: "seat-label", fill: isHero ? "#f5c542" : "#e7eaf0" }, pos));
      const sub = isHero ? "HÉROS" : pos === "SB" ? "0.5 BB" : pos === "BB" ? "1 BB" : (hasVision ? (live ? "en jeu" : "couché") : "");
      g1.appendChild(svgEl("text", { x: sx, y: sy + 12, "text-anchor": "middle", class: "seat-sub" }, sub));
      svg.appendChild(g1);
      if (pos === "BTN") {
        const dx = CX + (RX - 46) * Math.cos(a), dy = CY + (RY - 34) * Math.sin(a);
        svg.appendChild(svgEl("circle", { cx: dx, cy: dy, r: 10, fill: "#f7f7f4", stroke: "#999", "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: dx, y: dy + 4, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: "#111" }, "D"));
      }
    });

    // Pot + board
    const pot = g.pot_bb != null ? `${g.pot_bb} BB` : (v && v.pot != null ? v.pot : "—");
    svg.appendChild(svgEl("text", { x: CX, y: CY - 34, "text-anchor": "middle", class: "pot-text" }, `POT ${pot}`));
    const board = (v && (v.raw_board || v.board)) || [];
    const cw = 34, ch = 46, gap = 6, n = 5;
    const x0 = CX - (n * cw + (n - 1) * gap) / 2;
    for (let i = 0; i < n; i++) {
      const x = x0 + i * (cw + gap), y = CY - 20;
      const code = board[i];
      if (i < board.length) {
        svg.appendChild(svgEl("rect", { x, y, width: cw, height: ch, rx: 5, fill: "#f7f7f4" }));
        if (code) {
          const s = code[code.length - 1].toLowerCase();
          const r = code[0] === "1" ? "10" : code[0] === "T" ? "10" : code[0];
          svg.appendChild(svgEl("text", { x: x + cw / 2, y: y + 20, "text-anchor": "middle", "font-size": 16, "font-weight": 700, "font-family": "Georgia,serif", fill: suitColor(s) }, r));
          svg.appendChild(svgEl("text", { x: x + cw / 2, y: y + 39, "text-anchor": "middle", "font-size": 16, fill: suitColor(s) }, SUIT_SYM[s] || "?"));
        } else {
          svg.appendChild(svgEl("text", { x: x + cw / 2, y: y + 29, "text-anchor": "middle", "font-size": 14, fill: "#888" }, "?"));
        }
      } else {
        svg.appendChild(svgEl("rect", { x, y, width: cw, height: ch, rx: 5, fill: "none", stroke: "rgba(255,255,255,.14)", "stroke-dasharray": "3 3" }));
      }
    }
    const hr = v && v.hand_rank;
    if (hr) {
      svg.appendChild(svgEl("text", { x: CX, y: CY + 58, "text-anchor": "middle", class: "hand-rank-text" }, hr.detail));
    }
    $("table-meta").textContent = `${size}-max · ${(v && v.players_in_hand) || "—"} en jeu · ${g.street || "—"}`;
  }

  // ------------------------------------------------------------------ controles
  function syncControls() {
    const c = ui.config;
    if (!c) return;
    document.querySelectorAll("#seg-size button").forEach((b) => b.classList.toggle("on", Number(b.dataset.v) === Number(c.table_size)));
    const order = ui.positions[c.table_size] || [];
    const grid = $("pos-grid");
    if (grid.dataset.size !== String(c.table_size)) {
      grid.dataset.size = String(c.table_size);
      grid.innerHTML = "";
      order.forEach((p) => {
        const b = document.createElement("button");
        b.textContent = p;
        b.dataset.v = p;
        // Un choix manuel desactive la position auto, sinon il serait ecrase.
        b.onclick = () => sendConfig({ hero_position: p, auto_position: false });
        grid.appendChild(b);
      });
      const op = $("sel-opener");
      op.innerHTML = order.map((p) => `<option value="${p}">${p}</option>`).join("");
    }
    grid.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === c.hero_position));
    $("tg-autopos").checked = c.auto_position !== false;
    $("tg-autosave").checked = !!c.save_captures;
    setIfIdle("sel-savemode", c.save_mode || "street");
    $("pos-src").textContent = c.hero_position_source === "auto" ? "· détectée" : "";
    setIfIdle("sel-scenario", c.scenario);
    setIfIdle("sel-opener", c.opener);
    setIfIdle("in-facing", c.facing_bet_bb);
    setIfIdle("in-bb", c.big_blind);
    setIfIdle("in-hz", c.analysis_hz);
    setIfIdle("in-thr", c.diff_threshold);
    const cap = c.capture || {};
    if (cap.mode === "monitor") setIfIdle("sel-monitor", String(cap.monitor));
    if (cap.mode === "window" && !$("sel-window").querySelector(`option[value="${CSS.escape(cap.window_title || "")}"]`)) {
      const o = document.createElement("option");
      o.value = o.textContent = cap.window_title || "";
      $("sel-window").appendChild(o);
    }
    if (cap.mode === "window") setIfIdle("sel-window", cap.window_title || "");
    $("btn-select").disabled = cap.mode === "image";
  }
  function setIfIdle(id, val) {
    const el = $(id);
    if (document.activeElement !== el && val != null) el.value = val;
  }

  function bindControls() {
    document.querySelectorAll("#seg-size button").forEach((b) => (b.onclick = () => sendConfig({ table_size: Number(b.dataset.v) })));
    $("sel-scenario").onchange = (e) => sendConfig({ scenario: e.target.value });
    $("sel-opener").onchange = (e) => sendConfig({ opener: e.target.value });
    $("in-facing").onchange = (e) => sendConfig({ facing_bet_bb: Number(e.target.value) || 0 });
    document.querySelectorAll("#facing-chips button").forEach((b) => (b.onclick = () => {
      $("in-facing").value = b.dataset.v;
      sendConfig({ facing_bet_bb: Number(b.dataset.v) });
    }));
    $("in-bb").onchange = (e) => { const v = Number(e.target.value); if (v > 0) sendConfig({ big_blind: v }); };
    $("in-hz").onchange = (e) => { const v = Number(e.target.value); if (v > 0) sendConfig({ analysis_hz: v }); };
    $("in-thr").onchange = (e) => sendConfig({ diff_threshold: Math.max(0, Number(e.target.value) || 0) });
    $("sel-monitor").onchange = (e) => sendConfig({ capture: { mode: "monitor", monitor: Number(e.target.value) } });
    $("btn-window").onclick = () => {
      const t = $("sel-window").value;
      if (!t) { toast("Choisissez d'abord une fenêtre dans la liste"); return; }
      sendConfig({ capture: { mode: "window", window_title: t } });
    };
    $("btn-winrefresh").onclick = loadWindows;
    $("sel-window").addEventListener("focus", loadWindows);
    $("btn-full").onclick = () => sendConfig({ capture: { mode: "monitor", monitor: Number($("sel-monitor").value || 1) } });

    const ov = $("tg-overlay");
    ov.checked = ui.overlay;
    ov.onchange = () => {
      ui.overlay = ov.checked;
      try { localStorage.setItem("ogh.overlay", ui.overlay ? "1" : "0"); } catch (e) { /* ignore */ }
      send({ overlay: ui.overlay });
    };
    $("tg-autopos").onchange = (e) => sendConfig({ auto_position: e.target.checked });
    $("tg-autosave").onchange = (e) => sendConfig({ save_captures: e.target.checked });
    $("sel-savemode").onchange = (e) => sendConfig({ save_mode: e.target.value });
    $("btn-snap").onclick = async () => {
      try {
        const r = await fetch("/api/snapshot", { method: "POST" });
        const d = await r.json();
        if (r.ok) toast(`Image enregistrée : ${d.folder}/${d.file}`, true);
        else toast(d.detail || "Capture impossible");
      } catch (e) { toast("Capture impossible : serveur injoignable"); }
    };
    const fc = $("tg-4color");
    fc.checked = ui.fourColor;
    fc.onchange = () => {
      ui.fourColor = fc.checked;
      try { localStorage.setItem("ogh.4c", ui.fourColor ? "1" : "0"); } catch (e) { /* ignore */ }
      if (ui.state) onState(ui.state);
    };
    bindRegionSelect();
  }

  // -- selection d'une zone sur le flux -> region ecran absolue
  function bindRegionSelect() {
    const wrap = $("stream-wrap"), rectEl = $("sel-rect"), btn = $("btn-select");
    let start = null;
    btn.onclick = () => {
      ui.selecting = !ui.selecting;
      wrap.classList.toggle("selecting", ui.selecting);
      btn.classList.toggle("active", ui.selecting);
      $("sel-hint").classList.toggle("hidden", !ui.selecting);
    };
    // Rectangle reellement occupe par l'image (object-fit: contain).
    function imgBox() {
      const r = wrap.getBoundingClientRect();
      const iw = img.naturalWidth || 16, ih = img.naturalHeight || 10;
      const s = Math.min(r.width / iw, r.height / ih);
      const w = iw * s, h = ih * s;
      return { left: r.left + (r.width - w) / 2, top: r.top + (r.height - h) / 2, w, h, wrap: r };
    }
    wrap.addEventListener("pointerdown", (e) => {
      if (!ui.selecting) return;
      const b = imgBox();
      start = { x: Math.min(Math.max(e.clientX, b.left), b.left + b.w), y: Math.min(Math.max(e.clientY, b.top), b.top + b.h) };
      wrap.setPointerCapture(e.pointerId);
      rectEl.classList.remove("hidden");
      draw(start, start, b);
    });
    wrap.addEventListener("pointermove", (e) => { if (start) draw(start, clampPt(e), imgBox()); });
    wrap.addEventListener("pointerup", (e) => {
      if (!start) return;
      const b = imgBox(), end = clampPt(e);
      rectEl.classList.add("hidden");
      const x0 = Math.min(start.x, end.x) - b.left, y0 = Math.min(start.y, end.y) - b.top;
      const w = Math.abs(end.x - start.x), h = Math.abs(end.y - start.y);
      start = null;
      btn.click();
      const cr = ui.state && ui.state.capture_rect;
      if (!cr || w < 20 || h < 20) { if (!cr) toast("Zone de capture inconnue"); return; }
      const fx = cr.width / b.w, fy = cr.height / b.h;
      sendConfig({ capture: { mode: "region", region: {
        left: Math.round(cr.left + x0 * fx), top: Math.round(cr.top + y0 * fy),
        width: Math.round(w * fx), height: Math.round(h * fy) } } });
    });
    function clampPt(e) {
      const b = imgBox();
      return { x: Math.min(Math.max(e.clientX, b.left), b.left + b.w), y: Math.min(Math.max(e.clientY, b.top), b.top + b.h) };
    }
    function draw(a, c, b) {
      rectEl.style.left = `${Math.min(a.x, c.x) - b.wrap.left}px`;
      rectEl.style.top = `${Math.min(a.y, c.y) - b.wrap.top}px`;
      rectEl.style.width = `${Math.abs(c.x - a.x)}px`;
      rectEl.style.height = `${Math.abs(c.y - a.y)}px`;
    }
  }

  const esc = (s) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
  async function loadWindows() {
    try {
      const r = await fetch("/api/windows");
      const list = await r.json();
      const sel = $("sel-window");
      const cur = sel.value || ((ui.config && ui.config.capture && ui.config.capture.window_title) || "");
      // La page elle-meme et Claude sont exclues : les capturer donne un flux en miroir.
      const wins = list.filter((w) => !/OpenGTO|^Claude$/i.test(w.title));
      sel.innerHTML = `<option value="">— choisir une fenêtre —</option>` + wins.map((w) =>
        `<option value="${esc(w.title)}"${w.title === cur ? " selected" : ""}>${esc(w.title)}${w.minimized ? " (réduite)" : ""}</option>`).join("");
    } catch (e) { /* liste facultative */ }
  }

  async function loadConfig() {
    try {
      const r = await fetch("/api/config");
      const d = await r.json();
      ui.positions = d.positions;
      ui.config = d.config;
      $("sel-monitor").innerHTML = (d.monitors || []).map((m) =>
        `<option value="${m.index}">${m.index === 0 ? "Tous les écrans" : "Écran " + m.index} (${m.width}×${m.height})</option>`).join("");
      $("tess").textContent = d.tesseract ? "Tesseract OK" : "Tesseract introuvable";
      $("tess").style.color = d.tesseract ? "" : "#ff8589";
      syncControls();
    } catch (e) {
      toast("API indisponible");
    }
  }

  let toastTimer = null;
  function toast(text, ok) {
    const t = $("toast");
    t.textContent = text;
    t.classList.toggle("ok", !!ok);
    t.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.add("hidden"), 4000);
  }

  buildMatrix();
  bindControls();
  loadConfig().then(connect);
})();
