"use strict";

const $ = (id) => document.getElementById(id);
const categoryLabels = {
  sleep: "Сон", supplements: "Добавки", nutrition: "Питание",
  training: "Тренировки", recovery: "Восстановление", longevity: "Долголетие",
  methodology: "Методология"
};
const groupLabels = {
  lexical: "Лексический и гибридный поиск",
  rerank: "CrossEncoder и глубина кандидатов",
  transform: "Преобразования запросов"
};
const methodLabels = {
  dense: "Dense", bm25: "BM25", bm25_lemma: "BM25 + lemmas",
  hybrid: "Hybrid", hybrid_lemma: "Hybrid + lemmas", original: "Original",
  rewriting: "Rewriting", expansion: "Expansion", multi_query: "Multi-query",
  decomposition: "Decomposition", hyde: "HyDE"
};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Проверьте параметры запроса.");
  }
  return data;
}

function safeLink(url) {
  try {
    const parsed = new URL(url);
    return ["https:", "http:"].includes(parsed.protocol) ? parsed.href : null;
  } catch {
    return null;
  }
}

function renderSource(source, index, cited, open = false) {
  const card = element("article", undefined, "source");
  card.append(element("span", String(index + 1), "source-number"));
  const body = element("div");
  const heading = element("h3");
  const url = safeLink(source.url);
  const title = source.title || source.source;
  if (url) {
    const link = element("a", title + " ↗");
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    heading.append(link);
  } else {
    heading.textContent = title;
  }
  body.append(heading);
  const meta = element("div", undefined, "source-info");
  if (source.evidence_level) meta.append(element("span", "Уровень " + source.evidence_level, "chip"));
  if (cited) meta.append(element("span", "Цитируется", "chip"));
  meta.append(element("span", source.study_label || source.study_type || "Тип не определён"));
  if (source.year) meta.append(element("span", String(source.year)));
  if (source.pmid) meta.append(element("span", "PMID " + source.pmid));
  body.append(meta);
  const details = element("details");
  details.open = open;
  details.append(element("summary", "Фрагмент источника"), element("p", source.text));
  if (source.kind) details.append(element("p", "Тип текста: " + source.kind, "muted"));
  body.append(details);
  card.append(body);
  return card;
}

function renderAnswer(result) {
  $("answer-text").textContent = result.answer;
  $("answer-state").textContent = {
    answered: "По источникам", insufficient: "Недостаточно данных", unverified: "Ответ не подтверждён", retrieved: "Без генерации", scope: "Вне области сервиса"
  }[result.status] || "";
  const parts = [result.evidence.certainty];
  if (result.evidence.best_design_level) parts.push("Лучший дизайн среди цитируемых: " + result.evidence.best_design_level);
  if (result.searches) parts.push("Запросов: " + result.searches);
  if (result.elapsed_ms) parts.push((result.elapsed_ms / 1000).toFixed(1) + " с");
  if (result.fallback) parts.push("Использован исходный запрос");
  $("answer-meta").textContent = parts.join(" · ");
  $("source-count").textContent = result.sources.length ? "Фрагментов: " + result.sources.length : "Нет источников";
  $("sources").replaceChildren(...result.sources.map((s, i) => renderSource(s, i, result.cited.includes(i + 1), result.status !== "answered" && i === 0)));
  $("results").hidden = false;
}

$("settings-toggle").addEventListener("click", () => {
  const hidden = !$("settings").hidden;
  $("settings").hidden = hidden;
  $("settings-toggle").setAttribute("aria-expanded", String(!hidden));
});

function updateControls() {
  $("depth").disabled = !$("rerank").checked;
  $("backend").disabled = $("method").value.startsWith("bm25") && $("strategy").value !== "hyde";
}
["rerank", "method", "strategy"].forEach((id) => $(id).addEventListener("change", updateControls));

document.querySelectorAll("[data-question]").forEach((button) => {
  button.addEventListener("click", () => {
    $("question").value = button.dataset.question;
    $("question").focus();
  });
});

$("question-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("submit").disabled = true;
  $("results").hidden = true;
  $("status").classList.remove("error");
  $("status").textContent = "Ищу источники и формирую ответ. При первом запуске модели могут загружаться несколько минут.";
  const payload = {
    question: $("question").value.trim(),
    method: $("method").value,
    strategy: $("strategy").value,
    category: $("category").value || null,
    max_level: Number($("max-level").value) || null,
    backend: $("backend").value,
    rerank: $("rerank").checked,
    depth: Number($("depth").value)
  };
  try {
    const result = await api("/api/ask", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
    });
    renderAnswer(result);
    $("status").textContent = "";
  } catch (error) {
    $("status").textContent = error.message || "Не удалось связаться с сервером.";
    $("status").classList.add("error");
  } finally {
    $("submit").disabled = false;
  }
});

async function loadCorpus() {
  try {
    const result = await api("/api/corpus");
    $("corpus-name").textContent = result.label;
    $("corpus-details").textContent = result.documents + " публикаций · " + result.chunks + " фрагментов";
    for (const category of result.categories) {
      const option = element("option", categoryLabels[category] || category);
      option.value = category;
      $("category").append(option);
    }
  } catch {
    $("corpus-details").textContent = "Не удалось загрузить сведения о корпусе.";
  }
}

function methodName(value) {
  return methodLabels[value] || value.replace("hybrid_lemma", "Hybrid + lemmas").replace("dense", "Dense").replace("+rerank", " + rerank");
}

function metricTable(rows, selected) {
  const wrapper = element("div", undefined, "table-wrap");
  const table = element("table");
  const headers = [["Метод", "method"], ["Hit@1", "hit_at_1"], ["Hit@3", "hit_at_3"],
    ["MRR@5", "mrr_at_5"], ["Coverage@5", "coverage_at_5"], ["Время, мс", "ms"]];
  if (rows.some(row => row.candidate_coverage !== undefined)) headers.push(["Кандидаты", "candidate_coverage"]);
  if (rows.some(row => row.searches !== undefined)) headers.push(["Поисков", "searches"], ["JSON", "valid_json"], ["Fallback", "fallback"]);
  const head = element("thead");
  const tr = element("tr");
  headers.forEach(([label]) => tr.append(element("th", label)));
  head.append(tr);
  const body = element("tbody");
  for (const row of rows) {
    const line = element("tr", undefined, row.method === selected ? "selected" : "");
    for (const [, key] of headers) {
      const value = row[key];
      line.append(element("td", key === "method" ? methodName(value) :
        value === undefined ? "—" : key === "ms" ? Number(value).toFixed(1) : Number(value).toFixed(3)));
    }
    body.append(line);
  }
  table.append(head, body);
  wrapper.append(table);
  return wrapper;
}

async function loadEvaluation() {
  const target = $("evaluation-content");
  target.replaceChildren(element("p", "Загрузка результатов…", "muted"));
  try {
    const data = await api("/api/evaluation");
    if (!data.available) {
      const card = element("div", undefined, "evaluation-card");
      card.append(element("h2", "Эксперименты ещё не запущены"),
        element("p", "Метрики появятся после запуска сравнения методов на сервере. Подготовленные значения не подставляются."),
        element("code", "python -m backend.evaluation"));
      target.replaceChildren(card);
      return;
    }
    const items = [element("p", data.corpus + " · " + data.chunks + " фрагментов", "muted")];
    for (const group of data.groups) {
      const card = element("article", undefined, "evaluation-card");
      card.append(element("h2", groupLabels[group.group] || group.group),
        element("p", "Выбран на dev: " + methodName(group.selected)),
        metricTable(group.dev, group.selected));
      if (group.test.length) {
        card.append(element("h3", "Отложенные вопросы"), metricTable(group.test, group.selected));
      }
      items.push(card);
    }
    const present = new Set(data.groups.map(group => group.group));
    for (const [group, label] of Object.entries(groupLabels)) {
      if (!present.has(group)) {
        const card = element("article", undefined, "evaluation-card");
        card.append(element("h2", label), element("p", "Результаты появятся после запуска соответствующего эксперимента."),
          element("code", "python -m backend.evaluation --group " + group));
        items.push(card);
      }
    }
    target.replaceChildren(...items);
  } catch (error) {
    target.replaceChildren(element("p", error.message, "status error"));
  }
}

function setPage(evaluation) {
  $("search-page").hidden = evaluation;
  $("evaluation-page").hidden = !evaluation;
  $("search-tab").classList.toggle("active", !evaluation);
  $("evaluation-tab").classList.toggle("active", evaluation);
  $("search-tab").setAttribute("aria-selected", String(!evaluation));
  $("evaluation-tab").setAttribute("aria-selected", String(evaluation));
  if (evaluation) loadEvaluation();
}
$("search-tab").addEventListener("click", () => setPage(false));
$("evaluation-tab").addEventListener("click", () => setPage(true));
loadCorpus();
updateControls();
