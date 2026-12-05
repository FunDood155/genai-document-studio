"use strict";

const byId = (id) => document.getElementById(id);
const question = byId("question");
const scope = byId("scope");
const topK = byId("top-k");
const mode = byId("mode");
const selected = new Set();
const results = new Map();
const titles = { rag: "RAG · Document context", normal: "Normal LLM · No document context" };
let documents = [];
let busy = true;
let generationAvailable = false;

function element(tag, content, cls) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (cls) node.className = cls;
  return node;
}

function notice(id, message) {
  const node = byId(id);
  node.textContent = message || "";
  node.hidden = !message;
}

function controls() {
  const missingQuestion = !question.value.trim();
  const emptyScope = !documents.length || (scope.value === "selected" && !selected.size);
  byId("index").disabled = busy || !byId("file").files.length;
  byId("search").disabled = busy || missingQuestion || emptyScope;
  byId("ask").disabled = busy || missingQuestion || !generationAvailable || (mode.value === "rag" && emptyScope);
  for (const node of document.querySelectorAll("#documents button, #documents input, #file, #scope, #top-k, #mode")) {
    node.disabled = busy;
  }
  byId("scope-help").textContent = scope.value === "selected"
    ? `${selected.size} selected document(s).`
    : "Search includes all indexed documents.";
}

async function api(path, options) {
  const response = await fetch(path, { cache: "no-store", ...options });
  if (response.status === 204) return {};
  const body = await response.json().catch(() => null);
  if (!body) throw new Error("The local app returned an unexpected response.");
  if (!response.ok) throw Object.assign(new Error(body.error || "Request failed."), { body });
  return body;
}

async function work(statusId, loading, action, onError) {
  if (busy) return;
  busy = true;
  controls();
  notice(statusId, loading);
  try {
    await action();
  } catch (error) {
    notice(statusId, error.message || "Request failed. Check that Flask is running.");
    onError?.(error);
  } finally {
    busy = false;
    controls();
  }
}

function renderLibrary() {
  const list = byId("documents");
  list.replaceChildren();
  const count = documents.reduce((sum, document) => sum + document.chunks, 0);
  byId("counts").textContent = `${documents.length} docs · ${count} chunks`;
  if (!documents.length) list.append(element("p", "No documents indexed yet.", "hint"));
  for (const item of documents) {
    const card = element("article", undefined, "document");
    const checkbox = element("input");
    checkbox.type = "checkbox";
    checkbox.checked = selected.has(item.id);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        selected.add(item.id);
        scope.value = "selected";
      } else {
        selected.delete(item.id);
      }
      controls();
    });
    const label = element("label");
    label.append(checkbox, element("span", item.name));
    const summary = [
      "Indexed", `${item.chunks} chunk(s)`, item.pages && `${item.pages} page(s)`,
    ].filter(Boolean).join(" · ");
    card.append(label, element("p", summary, "hint"));
    if (item.skipped_pages.length) {
      card.append(element("p", `Pages without text: ${item.skipped_pages.join(", ")}`, "hint"));
    }
    const remove = element("button", "Delete");
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete ${item.name}`);
    remove.addEventListener("click", () => {
      if (!confirm(`Delete “${item.name}” and its indexed passages from this device?`)) return;
      work("library-status", "Deleting indexed passages…", async () => {
        await api(`/api/documents/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        selected.delete(item.id);
        documents = documents.filter((document) => document.id !== item.id);
        results.clear();
        renderAnswers();
        showSources([], "Index updated. Search again for current results.");
        renderLibrary();
        notice("library-status", "Document deleted.");
      });
    });
    card.append(remove);
    list.append(card);
  }
}

function sourceLocation(source) {
  if (source.page) return `PDF page ${source.page} · chunk ${source.chunk}`;
  const lines = source.line_start === source.line_end
    ? `line ${source.line_start}` : `lines ${source.line_start}–${source.line_end}`;
  return `${lines} · chunk ${source.chunk}`;
}

function showSources(sources, description, openLabel) {
  const list = byId("passages");
  list.replaceChildren();
  byId("passage-status").textContent = description;
  let chosen;
  for (const source of sources) {
    const details = element("details", undefined, "passage");
    const summary = element("summary", `${source.label} · ${source.filename}`);
    details.append(
      summary,
      element("p", `${sourceLocation(source)} · cosine similarity ${source.similarity.toFixed(3)}`, "hint"),
      element("p", source.text, "passage-text"),
    );
    if (source.label === openLabel) {
      details.open = true;
      chosen = summary;
    }
    list.append(details);
  }
  chosen?.focus();
}

function renderAnswers() {
  const section = byId("comparison");
  section.replaceChildren();
  byId("welcome").hidden = results.size > 0;
  for (const [responseMode, result] of results) {
    const card = element("article", undefined, "answer");
    card.append(element("h2", titles[responseMode]), element("p", result.question, "question"));
    const message = result.insufficient_evidence && result.answer
      ? `Insufficient evidence. ${result.answer}`
      : result.answer || result.message;
    card.append(element("p", message, "answer-text"));
    const footer = element("div", undefined, "answer-footer");
    for (const label of result.citations || []) {
      const button = element("button", label);
      button.type = "button";
      button.setAttribute("aria-label", `Inspect source ${label}`);
      button.addEventListener("click", () => showSources(result.sources, "Passages from this RAG answer.", label));
      footer.append(button);
    }
    if (result.model) {
      const diagnostics = [result.model, `${result.latency_ms} ms`];
      if (result.usage?.total != null) diagnostics.push(`${result.usage.total} tokens`);
      footer.append(element("p", diagnostics.join(" · "), "hint"));
    }
    if (footer.childElementCount) card.append(footer);
    section.append(card);
  }
}

function requestData() {
  return {
    question: question.value.trim(), top_k: Number(topK.value),
    document_ids: scope.value === "selected" ? [...selected] : [],
  };
}

function post(path, body) {
  return api(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
}

byId("upload").addEventListener("submit", (event) => {
  event.preventDefault();
  if (byId("index").disabled) return;
  const form = new FormData(event.target);
  work("library-status", "Indexing… The first run may need to download the embedding model.", async () => {
    const { document: indexed } = await api("/api/documents", { method: "POST", body: form });
    documents.unshift(indexed);
    event.target.reset();
    renderLibrary();
    notice("library-status", `Indexed ${indexed.name}.`);
  });
});

byId("search").addEventListener("click", () => {
  const payload = requestData();
  work("request-state", "Searching the local index…", async () => {
    const { sources, cutoff } = await post("/api/search", payload);
    showSources(sources, sources.length
      ? `${sources.length} local passage(s) · cutoff ${cutoff.toFixed(2)}.`
      : "No passages met the cutoff. Try a more specific question or wider scope.");
    notice("request-state", sources.length ? "Local search complete. See the retrieval inspector." : "No matching passages found.");
  });
});

byId("question-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (byId("ask").disabled) return;
  const payload = { ...requestData(), mode: mode.value };
  work("request-state", payload.mode === "rag" ? "Retrieving passages and asking Gemini…" : "Asking Gemini without documents…", async () => {
    const result = await post("/api/ask", payload);
    results.set(payload.mode, { ...result, question: payload.question });
    renderAnswers();
    if (payload.mode === "rag") {
      showSources(result.sources, result.sources.length ? "Passages supplied to Gemini." : "No passages met the relevance cutoff.");
    }
    notice("request-state", "");
  }, (error) => {
    if (payload.mode === "rag" && error.body?.sources) {
      showSources(error.body.sources, "Retrieved passages from the unsuccessful generation.");
    }
  });
});

for (const input of [question, mode, scope, topK, byId("file")]) {
  input.addEventListener("input", controls);
}

async function initialize() {
  const [service, library] = await Promise.allSettled([api("/api/status"), api("/api/documents")]);
  if (service.status === "fulfilled") {
    generationAvailable = service.value.generation_available;
    byId("model").textContent = service.value.model;
    notice("generation-state", service.value.message);
  } else {
    byId("model").textContent = "Service status unavailable";
    notice("generation-state", service.reason.message);
  }
  if (library.status === "fulfilled") {
    documents = library.value.documents;
  } else {
    notice("library-status", library.reason.message);
  }
  renderLibrary();
  busy = false;
  controls();
}

controls();
initialize();
