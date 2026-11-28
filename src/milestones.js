// Milestone / technique comparison panel: one card per approach with a select button, a one-line
// explanation and that approach's live sliders. Docks into the free space left of the game when there
// is room, otherwise collapses behind a toggle button.

export function createMilestonePanel({ title: titleText = 'Rendering milestones', methods, shared, sections = [], initial, onSelect }) {
  const panel = el('div', 'ms-panel');
  const toggle = el('button', 'ms-toggle', 'controls');
  toggle.onclick = () => panel.classList.toggle('open');
  document.body.append(panel, toggle);

  const title = el('div', 'ms-title', titleText);
  panel.append(title);

  const cards = new Map();
  let active = null;

  for (const m of methods) {
    const card = el('div', 'ms-card');
    const left = el('div', 'ms-left');
    const btn = el('button', 'ms-btn', m.label);
    btn.onclick = () => select(m.id);
    left.append(btn, el('div', 'ms-desc', m.desc));
    card.append(left, sliderGroup(m.params, (key, v) => { if (active === m) m.apply(values(m)); m.onChange?.(key, v); }));
    panel.append(card);
    cards.set(m.id, { card, m });
  }

  // extra static sections (e.g. water look) — apply(key, value) like the shared card
  for (const sec of sections) {
    const card = el('div', 'ms-card ms-shared');
    const left = el('div', 'ms-left');
    left.append(el('div', 'ms-btn ms-static', sec.label), el('div', 'ms-desc', sec.desc));
    card.append(left, sliderGroup(sec.params, (key, v) => sec.apply(key, v)));
    panel.append(card);
  }

  if (shared) {
    const card = el('div', 'ms-card ms-shared');
    const left = el('div', 'ms-left');
    left.append(el('div', 'ms-btn ms-static', shared.label), el('div', 'ms-desc', shared.desc));
    card.append(left, sliderGroup(shared.params, (key, v) => shared.apply(key, v)));
    panel.append(card);
  }

  function values(m) { return Object.fromEntries(m.params.map((p) => [p.key, p.value])); }

  function select(id) {
    const entry = cards.get(id);
    if (!entry) return;
    for (const { card } of cards.values()) card.classList.remove('active');
    entry.card.classList.add('active');
    active = entry.m;
    onSelect(entry.m);
    entry.m.apply(values(entry.m));
  }

  // dock beside the game if the free margin is wide enough
  function layout(freeLeftPx) {
    const docked = freeLeftPx >= 300;
    panel.classList.toggle('docked', docked);
    toggle.style.display = docked ? 'none' : 'block';
    panel.style.width = docked ? Math.min(freeLeftPx - 20, 760) + 'px' : Math.min(innerWidth - 20, 440) + 'px';
  }

  // refresh the shared (physics) sliders, e.g. after switching between the 2D and 3D simulation
  function setShared(vals) { for (const p of shared?.params || []) if (p.key in vals && p._set) p._set(vals[p.key]); }

  select(initial ?? methods[0].id);
  // re-run the active method's apply (e.g. after a shared colour changed values it derives from)
  function reapply() { if (active) active.apply(values(active)); }
  return { select, layout, setShared, reapply, get active() { return active; } };
}

function sliderGroup(params, onInput) {
  const box = el('div', 'ms-sliders');
  for (const p of params) {
    const row = el('label', 'ms-row');
    const name = el('span', 'ms-name', p.label);
    if (p.buttons) { // a row of buttons (e.g. presets): { buttons: [{ label, title?, onClick }] }
      const r = el('div', 'ms-row'), wrap = el('div', 'ms-btnrow');
      for (const b of p.buttons) {
        const btn = el('button', 'ms-preset', b.label);
        if (b.title) btn.title = b.title;
        btn.onclick = () => b.onClick();
        wrap.append(btn);
      }
      r.append(el('span', 'ms-name', p.label || ''), wrap, el('span', 'ms-val', ''));
      box.append(r);
      continue;
    }
    if (p.color) { // colour picker parameter
      const inp = document.createElement('input');
      Object.assign(inp, { type: 'color', value: p.value, className: 'ms-color' });
      const out = el('span', 'ms-val', p.value);
      inp.oninput = () => { p.value = inp.value; out.textContent = inp.value; onInput(p.key, p.value); };
      p._set = (v) => { p.value = v; inp.value = v; out.textContent = v; };
      row.append(name, inp, out);
      box.append(row);
      continue;
    }
    if (p.options) { // dropdown parameter
      const sel = document.createElement('select');
      sel.className = 'ms-select';
      for (const opt of p.options) { const e = document.createElement('option'); e.value = opt; e.textContent = opt; sel.append(e); }
      sel.value = p.value;
      sel.onchange = () => { p.value = sel.value; onInput(p.key, p.value); };
      p._set = (v) => { p.value = v; sel.value = v; };
      row.append(name, sel, el('span', 'ms-val', ''));
      box.append(row);
      continue;
    }
    const input = document.createElement('input');
    // log sliders: the thumb moves through ratios, so wide ranges (10 … 3000) stay fine-grained at the low end
    const toPos = (v) => (p.log ? (Math.log(Math.max(v, p.min) / p.min) / Math.log(p.max / p.min)) * 1000 : v);
    const fromPos = (x) => {
      if (!p.log) return x;
      const v = p.min * Math.pow(p.max / p.min, x / 1000), st = p.step || 0;
      return st ? Math.round(v / st) * st : v;
    };
    if (p.log) Object.assign(input, { type: 'range', min: 0, max: 1000, step: 1, value: toPos(p.value) });
    else Object.assign(input, { type: 'range', min: p.min, max: p.max, step: p.step ?? (p.max - p.min) / 100, value: p.value });
    const out = el('span', 'ms-val', fmt(p.value, p.step));
    input.oninput = () => { p.value = fromPos(+input.value); out.textContent = fmt(p.value, p.step); onInput(p.key, p.value); };
    p._set = (v) => { p.value = v; input.value = toPos(v); out.textContent = fmt(v, p.step); };
    if (p.log) row.classList.add('ms-log');
    if (p.title) row.title = p.title;
    row.append(name, input, out);
    box.append(row);
  }
  return box;
}

function fmt(v, step) {
  const d = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
  return (+v).toFixed(d);
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
