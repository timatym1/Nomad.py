const $ = (id) => document.getElementById(id);
const fmt = (n, digits = 0) => n.toLocaleString("ru-RU", { maximumFractionDigits: digits });
const PAGE = 100;

// [заголовок, значение, это количество/деньги]
const COLUMNS = [
  ["Точка", (r) => r.outlet],
  ["Тип", (r) => r.type],
  ["Район", (r) => r.district],
  ["Товар", (r) => r.sku],
  ["Шт/мес", (r) => fmt(r.units, 1), true],
  ["₸/мес", (r) => fmt(r.amount), true],
  ["Кг/мес", (r) => fmt(r.kg, 1), true],
  ["Почему", (r) => r.reason],
];

let reps = [];
let rows = [];
let action = "new";
let limit = PAGE;

function makeRow(tag, values) {
  const tr = document.createElement("tr");
  for (const value of values) {
    const cell = document.createElement(tag);
    cell.textContent = value;
    tr.append(cell);
  }
  return tr;
}

function card(title, value, note) {
  const box = document.createElement("div");
  box.className = "card";
  for (const [tag, text] of [["div", title], ["strong", value], ["span", note]]) {
    const el = document.createElement(tag);
    el.textContent = text;
    box.append(el);
  }
  return box;
}

function renderCards(rep) {
  const t = rep.totals;
  const sums = (x) => `${fmt(x.amount)} ₸ · ${fmt(x.units)} шт · ${fmt(x.kg)} кг в месяц`;
  $("cards").replaceChildren(
    card("Новые постановки", fmt(t.new.count), "Прогноз: " + sums(t.new)),
    card("Уже берут (пар «точка × товар»)", fmt(t.current.count), sums(t.current)),
    card("Сюда не продавать", fmt(t.do_not_sell.count), "Товар перестали брать"),
  );
}

function renderTable() {
  const columns = action === "do_not_sell" ? COLUMNS.filter((c) => !c[2]) : COLUMNS;
  const query = $("search").value.trim().toLowerCase();
  const found = rows.filter(
    (r) => r.action === action && `${r.outlet} ${r.type} ${r.sku}`.toLowerCase().includes(query),
  );
  $("head").replaceChildren(makeRow("th", columns.map((c) => c[0])));
  $("rows").replaceChildren(...found.slice(0, limit).map((r) => makeRow("td", columns.map((c) => c[1](r)))));
  if (!found.length) $("rows").append(makeRow("td", ["Ничего не найдено"]));
  $("more").hidden = found.length <= limit;
  $("more").textContent = `Показать ещё (осталось ${fmt(found.length - limit)})`;
  for (const button of $("tabs").children) {
    button.setAttribute("aria-pressed", button.dataset.action === action);
  }
}

function renderTeam(rep) {
  const team = reps.filter((r) => r.supervisor === rep.supervisor);
  const sum = (get) => team.reduce((total, r) => total + get(r.totals), 0);
  const line = (name, count, fresh, current, stop) =>
    makeRow("td", [name, fmt(count), fmt(fresh), fmt(current), fmt(stop)]);

  $("team-title").textContent = `Команда супервайзера ${rep.supervisor}`;
  $("team-head").replaceChildren(
    makeRow("th", ["ТП", "Новых", "Новые, ₸/мес", "Уже берут, ₸/мес", "Не продавать"]),
  );
  $("team-rows").replaceChildren(
    ...team.map((r) => {
      const t = r.totals;
      const tr = line(r.name, t.new.count, t.new.amount, t.current.amount, t.do_not_sell.count);
      tr.classList.toggle("selected", r.id === rep.id);
      tr.onclick = () => select(r.id);
      return tr;
    }),
  );
  const total = line(
    "Итого",
    sum((t) => t.new.count),
    sum((t) => t.new.amount),
    sum((t) => t.current.amount),
    sum((t) => t.do_not_sell.count),
  );
  total.className = "total";
  $("team-rows").append(total);
}

async function load(name) {
  const response = await fetch(`data/${name}.json`);
  if (!response.ok) throw new Error(`Не открылся data/${name}.json (${response.status})`);
  return response.json();
}

async function select(id) {
  $("rep").value = id;
  const data = await load(id);
  if ($("rep").value !== id) return; // пока грузили, выбрали другого ТП
  const rep = reps.find((r) => r.id === id);
  rows = data;
  limit = PAGE;
  renderCards(rep);
  renderTable();
  renderTeam(rep);
}

function showError(error) {
  $("cards").textContent = error.message;
}

async function start() {
  reps = await load("reps");
  for (const r of reps) $("rep").append(new Option(`${r.name} (${r.id})`, r.id));
  await select(reps[0].id);
}

$("rep").onchange = () => select($("rep").value).catch(showError);
$("search").oninput = () => { limit = PAGE; renderTable(); };
$("more").onclick = () => { limit += PAGE; renderTable(); };
$("tabs").onclick = (event) => {
  if (!event.target.dataset.action) return;
  action = event.target.dataset.action;
  limit = PAGE;
  renderTable();
};

start().catch(showError);