const $ = (selector) => document.querySelector(selector);
const fmt = (n, digits = 0) => {
  if (n === null || n === undefined) return "—";
  const value = Number(n);
  return Number.isFinite(value)
    ? value.toLocaleString("ru-RU", { maximumFractionDigits: digits })
    : "—";
};
const money = (n) => (n === null || n === undefined ? "—" : n >= 1e6 ? `${fmt(n / 1e6, 1)} млн ₸` : `${fmt(n)} ₸`);
const MONTHS = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"];
const FEATURES = {
  type: "Тип точки",
  sku_negative_units_12m: "Возвраты товара за год",
  outlet_group_recent_ship_3m: "Группа товара в точке, 3 мес",
  area_m2: "Площадь точки",
  sku_recent_ship_3m: "Отгрузки товара, 3 мес",
  sku_recent_return_3m: "Возвраты товара, 3 мес",
  sku_recent_ship_1m: "Отгрузки товара, 1 мес",
  outlet_group_recent_ship_1m: "Группа товара в точке, 1 мес",
};
const BANDS = { zero: "0 штук", "(0,5]": "до 5", "(5,15]": "5–15", "(15,50]": "15–50", "50+": "от 50" };

let data;
const cache = new Map();
const state = { rep: "R01", outlet: 0, sku: 0 };

// Создаёт элемент: тег, свойства, дочерние узлы или строки
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "tip") node.dataset.tip = value;
    else if (key === "style") node.style.cssText = value;
    else node[key] = value;
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

async function load(path) {
  const response = await fetch(`data/${path}`);
  if (!response.ok) throw new Error(`Не открылся data/${path} (${response.status})`);
  return response.json();
}

function repData(id) {
  if (!cache.has(id)) {
    const request = load(`rep/${id}.json`);
    request.catch(() => cache.delete(id));
    cache.set(id, request);
  }
  return cache.get(id);
}

/* ---------- графики ---------- */

// Горизонтальные столбцы: rows = [{label, series: [{value, text, kind, tip}]}]
function bars(target, rows) {
  const max = Math.max(1, ...rows.flatMap((r) => r.series.map((s) => s.value)));
  $(target).replaceChildren(
    el("div", { className: "bars" }, ...rows.map((row) =>
      el("div", { className: "bar-row" },
        el("span", {}, row.label),
        el("div", {}, ...row.series.map((s) =>
          el("div", { className: `bar ${s.kind || ""}`, tip: s.tip || `${row.label}: ${s.text}` },
            el("i", { style: `width:${(s.value / max) * 75}%` }),
            el("em", {}, s.text))))))),
  );
}

// Вертикальные столбцы: items = [{label, value, text, tip, kind}]
function columns(target, items) {
  const max = Math.max(1, ...items.map((i) => i.value));
  $(target).replaceChildren(...items.map((item) =>
    el("div", { tip: item.tip },
      el("b", {}, item.text),
      el("i", { className: item.kind || "", style: `height:${(item.value / max) * 80}%` }),
      el("span", {}, item.label))));
}

// Точечный график «факт — прогноз» в логарифмических шкалах
function scatter() {
  const box = $("#scatter");
  const width = box.clientWidth;
  if (!width) return;
  const height = Math.min(360, Math.max(260, width * 0.66));
  const pad = { left: 44, right: 10, top: 10, bottom: 34 };
  const maxValue = Math.max(0, ...data.scatter.flat());
  const top = Math.max(1, Math.log1p(maxValue));
  const x = (v) => pad.left + (Math.log1p(v) / top) * (width - pad.left - pad.right);
  const y = (v) => height - pad.bottom - (Math.log1p(v) / top) * (height - pad.top - pad.bottom);
  const ns = "http://www.w3.org/2000/svg";
  const make = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text) node.textContent = text;
    return node;
  };
  const svg = make("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Факт против прогноза по проверочным парам" });
  for (const tick of [0, 1, 10, 100, 1000]) {
    svg.append(
      make("line", { x1: pad.left, x2: width - pad.right, y1: y(tick), y2: y(tick), stroke: "#223040" }),
      make("text", { x: pad.left - 8, y: y(tick) + 4, "text-anchor": "end" }, fmt(tick)),
      make("text", { x: x(tick), y: height - 18, "text-anchor": "middle" }, fmt(tick)),
    );
  }
  svg.append(
    make("text", { x: width - pad.right, y: height - 3, "text-anchor": "end" }, "факт, шт/мес →"),
    make("text", { x: pad.left, y: pad.top + 4 }, "↑ прогноз"),
  );
  const dots = make("g", { fill: "#3987e5", "fill-opacity": "0.5" });
  for (const [actual, pred] of data.scatter) dots.append(make("circle", { cx: x(actual), cy: y(pred), r: 2.6 }));
  const hover = make("circle", { r: 5, fill: "none", stroke: "#eef3f8", "stroke-width": 2, visibility: "hidden" });
  svg.append(dots, make("line", { x1: x(0), y1: y(0), x2: x(Math.expm1(top)), y2: y(Math.expm1(top)), stroke: "#eef3f8", "stroke-opacity": ".45", "stroke-dasharray": "5 5" }), hover);

  svg.addEventListener("pointermove", (event) => {
    const rect = svg.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    let best = null;
    let distance = 144;
    for (const [actual, pred] of data.scatter) {
      const d = (x(actual) - px) ** 2 + (y(pred) - py) ** 2;
      if (d < distance) [best, distance] = [[actual, pred], d];
    }
    hover.setAttribute("visibility", best ? "visible" : "hidden");
    if (best) {
      hover.setAttribute("cx", x(best[0]));
      hover.setAttribute("cy", y(best[1]));
      svg.dataset.tip = `Факт: ${fmt(best[0], 1)} шт\nПрогноз: ${fmt(best[1], 1)} шт`;
    } else delete svg.dataset.tip;
    showTip(event);
  });
  box.replaceChildren(svg);
}

function kpis(target, items) {
  $(target).replaceChildren(...items.map(([label, value, note]) =>
    el("div", { className: "kpi" }, el("span", {}, label), el("b", {}, value), el("small", {}, note))));
}

function showTip(event) {
  const tip = $("#tip");
  const source = event.target.closest?.("[data-tip]");
  tip.hidden = !source;
  if (!source) return;
  tip.textContent = source.dataset.tip;
  const left = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const top = event.clientY + 16 + tip.offsetHeight > window.innerHeight ? event.clientY - tip.offsetHeight - 12 : event.clientY + 16;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${top}px`;
}

/* ---------- демо ---------- */

// Что советует система по паре [категория, статус, штуки, прогноз test, история, тенге из плана]
function judge(pair, sku) {
  const [, status, planUnits, modelForecast, history] = pair;
  const active = history ? history.filter((v) => v > 0).length : 0;
  const hasForecast = modelForecast !== null && Number.isFinite(Number(modelForecast));

  if (status === 2) {
    return {
      kind: "new",
      title: "Рекомендуем поставить",
      units: planUnits,
      label: "объём новой постановки по плану, штук в месяц",
      modelForecast: hasForecast ? modelForecast : null,
    };
  }
  if (status === 1) {
    return {
      kind: "current",
      title: "Уже берут — держать в ассортименте",
      units: planUnits,
      label: "объём по текущему плану, штук в месяц",
      modelForecast: hasForecast ? modelForecast : null,
    };
  }
  if (status === 3) {
    return {
      kind: "stop",
      title: "Не продавать без дополнительной проверки",
      units: hasForecast ? modelForecast : null,
      label: "полный прогноз модели, штук в месяц",
      modelForecast: hasForecast ? modelForecast : null,
    };
  }
  if (hasForecast) {
    return {
      kind: 2 * modelForecast >= sku.minPack ? "none" : "weak",
      title: active ? "Пара вне плана: прогноз модели доступен" : "Кандидат вне текущего плана",
      units: modelForecast,
      label: "полный прогноз модели, штук в месяц",
      modelForecast,
    };
  }
  return {
    kind: "none",
    title: "Прогноз для пары не загружен",
    units: null,
    label: "требуется проверить экспорт данных",
    modelForecast: null,
  };
}

function reasons(pair, sku, outlet) {
  const [category, status, units, test, history] = pair;
  const active = history ? history.filter((v) => v > 0).length : 0;
  const forecast = status === 2 ? units : test;
  const list = [
    `${outlet.type}${outlet.area ? `, ${outlet.area} м²` : ""}, ${outlet.locality}`,
    active ? `Отгрузки были в ${active} из 12 месяцев` : "Товар сюда не отгружался весь год",
  ];
  if (forecast !== null && status !== 1) {
    list.push(`За 2 месяца: ${fmt(2 * forecast, 1)} шт при минимальной партии ${sku.minPack}`);
  }
  list.push(category === "KA" ? "Категория KA: сеть, своя шкала" : `Категория ${category} по этому товару (P4 — самый высокий прогноз)`);
  return list;
}

async function renderDemo() {
  const { rep, outlet: outletIndex, sku: skuIndex } = state;
  const outlets = await repData(rep);
  if (rep !== state.rep || outletIndex !== state.outlet || skuIndex !== state.sku) return;
  const outlet = outlets[outletIndex];
  const sku = data.skus[skuIndex];
  const pair = outlet.pairs[skuIndex];
  const [category, , , , history] = pair;
  const result = judge(pair, sku);

  $("#d-rep").value = rep;
  $("#d-outlet").replaceChildren(...outlets.map((o, i) => new Option(`${o.id} · ${o.type} · ${o.district}`, i)));
  $("#d-outlet").value = outletIndex;
  $("#d-sku").value = skuIndex;

  const level = category === "KA" ? null : el("div", { className: "level", tip: `Уровень потенциала ${category}` },
    ...[1, 2, 3, 4].map((n) => el("i", { className: n <= Number(category.slice(1)) ? "on" : "" })));
  const hasUnits = result.units !== null;
  $("#verdict").replaceChildren(
    el("span", { className: `badge ${result.kind}` }, result.title),
    el("div", { className: "big" }, hasUnits ? fmt(result.units, 1) : "—", el("small", {}, result.label)),
    el("div", { className: "meta" },
      el("div", {}, el("span", {}, pair[5] !== null ? "Сумма по плану" : "Оценка по каталожной цене"), el("b", {}, hasUnits ? money(pair[5] ?? Math.round(result.units * sku.price)) : "—")),
      el("div", {}, el("span", {}, "Вес в месяц"), el("b", {}, hasUnits ? `${fmt(result.units * sku.weight, 1)} кг` : "—")),
      el("div", {}, el("span", {}, "Мин. партия"), el("b", {}, `${sku.minPack} шт`)),
      ...(result.modelForecast !== null
        ? [el("div", {}, el("span", {}, "Отдельный прогноз модели"), el("b", {}, `${fmt(result.modelForecast, 1)} шт/мес`))]
        : [])),
    level,
    el("ul", { className: "why" }, ...reasons(pair, sku, outlet).map((text) => el("li", {}, text))),
  );

  const items = data.trend.map((t, i) => {
    const value = history ? history[i] : 0;
    const month = MONTHS[Number(t.month.slice(5)) - 1];
    return { label: month, value, text: value ? fmt(value) : "0", tip: `${month} ${t.month.slice(0, 4)}: ${fmt(value)} шт` };
  });
  if (result.modelForecast !== null) {
    items.push({
      label: "модель",
      value: result.modelForecast,
      text: fmt(result.modelForecast),
      kind: "forecast",
      tip: `Полный прогноз модели: ${fmt(result.modelForecast, 1)} шт в месяц`,
    });
  }
  columns("#history", items);
  $("#history-note").textContent = history && history.some((v) => v > 0)
    ? "Нажмите или наведите на столбец, чтобы увидеть значение."
    : "За весь год отгрузок этой пары не было: сравнивать прогноз не с чем, это новая территория для точки.";

  const fresh = outlet.pairs.map((p, i) => ({ p, i })).filter(({ p }) => p[1] === 2);
  $("#outlet-new").replaceChildren(...(fresh.length
    ? fresh.map(({ p, i }) => el("button", { type: "button", onclick: () => show(rep, outletIndex, i) }, `${data.skus[i].name} · ${fmt(p[2])} шт/мес`))
    : ["В этом месяце новых постановок для точки нет."]));
}

function show(rep, outlet, sku) {
  Object.assign(state, { rep, outlet, sku });
  for (const b of $("#scenarios").children) b.setAttribute("aria-pressed", "false");
  renderDemo().catch(report);
}

// Находит первую пару, подходящую под условие
function find(outlets, test) {
  for (const [o, outlet] of outlets.entries()) {
    const s = outlet.pairs.findIndex((pair, i) => test(pair, data.skus[i], outlet));
    if (s >= 0) return [o, s];
  }
  return null;
}

async function setupDemo() {
  $("#d-rep").replaceChildren(...data.reps.map((r) => new Option(`${r.name} (${r.id})`, r.id)));
  $("#d-sku").replaceChildren(...data.skus.map((s, i) => new Option(s.name, i)));
  $("#d-rep").onchange = (e) => show(e.target.value, 0, state.sku);
  $("#d-outlet").onchange = (e) => show(state.rep, Number(e.target.value), state.sku);
  $("#d-sku").onchange = (e) => show(state.rep, state.outlet, Number(e.target.value));

  const outlets = await repData("R01");
  const scenarios = [
    ["Новая постановка", (p, s, o) => p[1] === 2 && !o.chain],
    ["Уже берут", (p, s, o) => p[1] === 1 && !o.chain && p[4] && p[4].every((v) => v > 0)],
    ["Не продавать", (p) => p[1] === 3],
    ["Не стоит ставить", (p, s) => p[1] === 0 && p[3] !== null && 2 * p[3] < s.minPack],
  ];
  const found = scenarios.map(([name, test]) => [name, find(outlets, test)]).filter(([, at]) => at);
  $("#scenarios").replaceChildren(...found.map(([name, [o, s]]) => {
    const button = el("button", { type: "button" }, name);
    button.onclick = () => {
      for (const item of $("#scenarios").children) item.setAttribute("aria-pressed", "false");
      show("R01", o, s);
      button.setAttribute("aria-pressed", "true");
    };
    return button;
  }));

  const fallback = found[0]?.[1] || [0, 0];
  const [o, s] = fallback;
  const firstOutlet = outlets[o];
  const firstSku = data.skus[s];
  if (!firstOutlet || !firstSku || !firstOutlet.pairs?.[s]) {
    throw new Error("В демо нет доступной пары «торговая точка × товар»");
  }
  heroCard(firstOutlet, firstSku, firstOutlet.pairs[s]);
  if ($("#scenarios").firstChild) {
    $("#scenarios").firstChild.click();
  } else {
    show("R01", o, s);
  }
}

function heroCard(outlet, sku, pair) {
  const units = pair[2];
  $("#hero-card").replaceChildren(
    el("span", { className: "badge new" }, "Рекомендация из плана"),
    el("h3", { style: "margin-top:18px" }, sku.name),
    el("p", { className: "hint" }, `Точка ${outlet.id} · ${outlet.type} · район ${outlet.district}`),
    el("div", { className: "big" }, fmt(units, 1), el("small", {}, "штук в месяц")),
    el("div", { className: "meta" },
      el("div", {}, el("span", {}, "Прогноз выручки"), el("b", {}, money(pair[5]))),
      el("div", {}, el("span", {}, "За 2 месяца"), el("b", {}, `${fmt((2 * units) / sku.minPack, 1)} мин. партии`))),
    el("ul", { className: "why" }, ...reasons(pair, sku, outlet).slice(0, 2).map((t) => el("li", {}, t))),
  );
}

/* ---------- разделы с цифрами ---------- */

function renderTeam() {
  const chosen = $("#supervisor").value;
  const team = data.reps.filter((r) => !chosen || r.supervisor === chosen).sort((a, b) => b.new.amount - a.new.amount);
  const max = Math.max(...data.reps.map((r) => r.new.amount));
  const head = el("tr", {}, ...["Представитель", "Супервайзер", "Новые, ₸ в месяц", "Уже берут, ₸ в месяц", "Не продавать"].map((t) => el("th", {}, t)));
  const rows = team.map((r) => {
    const open = () => { show(r.id, 0, state.sku); $("#demo").scrollIntoView(); };
    return el("tr", { tabIndex: 0, onclick: open, onkeydown: (e) => e.key === "Enter" && open() },
      el("td", {}, r.name),
      el("td", {}, r.supervisor),
      el("td", {}, el("div", { className: "bar" }, el("i", { style: `width:${(r.new.amount / max) * 140}px` }), el("em", {}, money(r.new.amount)))),
      el("td", {}, money(r.current.amount)),
      el("td", {}, fmt(r.stop.count)));
  });
  $("#reps").replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows));
}

function renderNumbers() {
  const { counts: c, quality: q, plan, success } = data;
  $("#facts").replaceChildren(...[[c.outlets, "торговых точек"], [c.skus, "товаров"], [c.siteForecastPairs, "полных прогнозов"], [c.reps, "представителей"]]
    .map(([value, label]) => el("div", {}, el("dt", {}, fmt(value)), el("dd", {}, label))));

  $("#baseline-callout").textContent =
    `Простое правило «похожие по типу точки продают похожее» (базовое решение кейса) ошибается в ${fmt(q.base.times, 2)} раза. METRIX — в ${fmt(q.model.times, 2)} раза.`;
  $("#value-callout").textContent =
    `В текущем плане ${fmt(plan.new)} новых постановок с прогнозом ${money(plan.amount)} в месяц по каталожной цене. Это оценка при условии, что все постановки сработают, а не гарантированная выручка.`;

  kpis("#plan-kpis", [
    ["Новые постановки", fmt(plan.new), "не больше 15 на представителя"],
    ["Прогноз выручки новых", money(plan.amount), "в месяц, по каталожной цене"],
    ["Уже берут", fmt(plan.current), "пар «точка × товар»"],
    ["Не продавать", fmt(plan.stop), "пар под вопросом"],
  ]);
  columns("#trend", data.trend.map((t) => {
    const month = MONTHS[Number(t.month.slice(5)) - 1];
    return { label: month, value: t.units, text: fmt(t.units / 1e6, 1), tip: `${month} ${t.month.slice(0, 4)}: ${fmt(t.units)} шт\nАктивных точек: ${fmt(t.outlets)}` };
  }));
  bars("#by-type", plan.byType.map((r) => ({
    label: r.name,
    series: [{ value: r.amount, text: money(r.amount), tip: `${r.name}: ${fmt(r.count)} постановок, ${money(r.amount)} в месяц` }],
  })));

  $("#results-intro").textContent =
    `${fmt(c.valPairs)} проверочных пар, пятикратная кросс-валидация: точка из проверки не участвует в обучении. Это внутренняя оценка, а не результат на скрытых данных.`;
  kpis("#quality-kpis", [
    ["Ошибка прогноза в разах", fmt(q.model.times, 2), `базовое решение: ${fmt(q.base.times, 2)}. Меньше лучше`],
    ["WAPE", `${fmt(q.model.wape, 1)}%`, `базовое: ${fmt(q.base.wape, 1)}%. Сумма ошибок к сумме продаж`],
    ["Прогнозы в пределах ±30%", `${fmt(q.model.within30, 1)}%`, `базовое: ${fmt(q.base.within30, 1)}%. Доля проверочных пар`],
    ["Отобранные пары взяли мин. партию", `${fmt(success.model.rate, 1)}%`, `базовое: ${fmt(success.base.rate, 1)}%. В среднем по парам: ${fmt(data.allPairsSuccess)}%`],
  ]);
  bars("#by-group", data.byGroup.map((g) => ({
    label: g.name,
    series: [{ value: g.model, text: fmt(g.model, 2) }, { value: g.base, text: fmt(g.base, 2), kind: "base" }],
  })));
  bars("#bands", data.bands.map((b) => ({
    label: `${BANDS[b.name] || b.name} (${fmt(b.n)} пар)`,
    series: [{ value: b.actual, text: `факт ${fmt(b.actual, 1)}`, kind: "actual" }, { value: b.model, text: `прогноз ${fmt(b.model, 1)}` }],
  })));
  bars("#importance", data.importance.map((f) => ({
    label: FEATURES[f.name] || f.name,
    series: [{ value: f.value, text: fmt(f.value, 1) }],
  })));

  const large = data.bands[data.bands.length - 1];
  const chain = plan.byType.find((r) => r.name === "сеть");
  $("#limits").replaceChildren(...[
    `Крупный спрос занижается: для пар от 50 штук факт ${fmt(large.actual)}, прогноз ${fmt(large.model)}.`,
    `${fmt(plan.repeated)} из ${fmt(plan.new)} новых постановок имеют такой же прогноз, как другая точка по тому же товару.`,
    chain ? `На сети приходится ${fmt((chain.amount / plan.amount) * 100)}% прогнозной выручки плана, а проверочных примеров по ним мало.` : "",
    `Правило «не продавать» грубое: в проверке на октябрь–ноябрь не взяли минимальную партию ${fmt(data.stopCheck.flagged)}% отмеченных пар (среди активных — ${fmt(data.stopCheck.active)}%).`,
    "Отбор новых постановок не учитывает вероятность неудачи.",
    "Есть только отгрузки дистрибьютора: остатки, промо и продажи покупателям не видны.",
  ].filter(Boolean).map((text) => el("li", {}, text)));

  const supervisors = [...new Set(data.reps.map((r) => r.supervisor))].sort();
  $("#supervisor").replaceChildren(new Option("Все", ""), ...supervisors.map((s) => new Option(s, s)));
  $("#supervisor").onchange = renderTeam;
  renderTeam();
}

/* ---------- страница ---------- */

function setupPage() {
  const nav = $("#nav");
  const burger = $(".burger");
  const toggle = (open) => { nav.classList.toggle("open", open); burger.setAttribute("aria-expanded", String(open)); };
  burger.onclick = () => toggle(!nav.classList.contains("open"));
  nav.onclick = (e) => e.target.tagName === "A" && toggle(false);
  document.addEventListener("pointermove", showTip);
  document.addEventListener("pointerdown", showTip);
  document.addEventListener("scroll", () => { $("#tip").hidden = true; }, { passive: true });

  if ("IntersectionObserver" in window) {
    const watcher = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) { entry.target.classList.add("in"); watcher.unobserve(entry.target); }
      }
    }, { rootMargin: "0px 0px -40px 0px" });
    for (const node of document.querySelectorAll(".block .grid, .block .pipeline, .block .kpis")) {
      node.classList.add("reveal");
      watcher.observe(node);
    }
  }
}

function report(error) {
  console.error(error);
  $("#verdict").textContent = `Не удалось загрузить данные: ${error.message}`;
}

async function start() {
  setupPage();
  data = await load("summary.json");
  renderNumbers();
  let width = 0;
  new ResizeObserver(() => {
    const next = $("#scatter").clientWidth;
    if (next !== width) { width = next; scatter(); }
  }).observe($("#scatter"));
  await setupDemo();
  if (location.hash) {
    const rawId = location.hash.slice(1);
    let targetId = rawId;
    try { targetId = decodeURIComponent(rawId); } catch { /* Ignore malformed fragments. */ }
    document.getElementById(targetId)?.scrollIntoView();
  }
}

start().catch(report);
