// Exercise the real frontend bootstrap and session controls in a DOM stub.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

function storage(initial = {}) {
  const values = new Map(Object.entries(initial));
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, String(value)),
    removeItem: (key) => values.delete(key),
  };
}
function element(tag = "div") {
  const selectors = new Map();
  return {
    tagName: tag, listeners: {},
    value: "", style: {}, dataset: {}, children: [], scrollHeight: 20,
    get textContent() { return (this.text || "") + this.children.map(child => child.textContent || "").join(""); },
    set textContent(value) { this.children = []; this.text = value; },
    classList: { add() {}, remove() {}, toggle() {} },
    addEventListener(type, callback) { this.listeners[type] = callback; }, setAttribute() {}, removeAttribute() {},
    appendChild(child) { this.children.push(child); }, append(...children) { this.children.push(...children); },
    insertBefore(child, before) { const index = this.children.indexOf(before); this.children.splice(index < 0 ? this.children.length : index, 0, child); },
    replaceChildren() { this.children = []; this.text = ""; }, querySelector(selector) { if (!selectors.has(selector)) selectors.set(selector, element()); return selectors.get(selector); },
    querySelectorAll() { return []; }, focus() {}, remove() {},
    showModal() {}, close() {},
    cloneNode() { return element(); },
    content: { firstElementChild: { cloneNode() { return element(); } } },
  };
}
const sessionStorage = storage({
  vakilsetu_session_id: "old-rent-draft",
  vakilsetu_access_token: "existing-auth-token",
  vakilsetu_user_id: "existing-user",
});
const localStorage = storage({
  vakilsetu_conversations: JSON.stringify([{ id: "old-rent-draft", title: "Rent agreement" }]),
});
const elements = new Map();
const requests = [];
const submissions = [];
const edits = [];
const locales = JSON.parse(fs.readFileSync(path.join(__dirname, "../frontend/drafting-locales.json"), "utf8"));
const context = {
  sessionStorage, localStorage, crypto: { randomUUID: () => "fresh-session" },
  performance: { now: () => 0 }, AbortController,
  setTimeout: (...args) => { const timer = setTimeout(...args); timer.unref(); return timer; }, clearTimeout,
  URL, URLSearchParams, setInterval, clearInterval,
  requestAnimationFrame: (callback) => callback(),
  document: {
    querySelector(selector) {
      if (!elements.has(selector)) elements.set(selector, element());
      return elements.get(selector);
    },
    querySelectorAll: () => [], createElement: element, createTextNode: (textContent) => ({ textContent }), body: element(),
  },
  fetch: async (url, options) => {
    requests.push(url);
    if (url === "/chat/stream") {
      submissions.push(JSON.parse(options.body));
      // Avoid a live API call; reaching the transport is what this check asserts.
      return { ok: false, status: 503, json: async () => ({}) };
    }
    if (url === "/draft/edit") {
      const body = JSON.parse(options.body); edits.push(body);
      const labels = locales[body.target_language];
      return { ok: true, json: async () => ({ language: body.target_language, version: (body.expected_version || 2) + 1, fields: { name: body.fields.name || "Updated name", facts: "Original facts" }, field_labels: { name: labels.role, facts: labels.outcome }, section_labels: { "Facts of the Case": labels.review }, unresolved_fields: [], sections: { "Facts of the Case": body.sections?.["Facts of the Case"] || "Updated draft" }, full_text: body.sections?.["Facts of the Case"] || "Updated draft", audit_findings: [], ui_text: labels }) };
    }
    if (url === "/frontend-assets/drafting-locales.json") return { ok: true, json: async () => locales };
    if (url.startsWith("/documents/doc-evidence/original?")) return { ok: true, blob: async () => new Blob(["%PDF-1.4"]) };
    return { ok: true, json: async () => ({ messages: [], documents: [] }) };
  },
};
let recognizer;
context.window = {
  SpeechRecognition: class {
    constructor() { recognizer = this; }
    start() { this.onstart(); }
  },
};
const source = fs.readFileSync(path.join(__dirname, "../frontend/app.js"), "utf8");
vm.runInNewContext(source.replace(/\}\)\(\);\s*$/, "globalThis.testApi = { state, ensureSessionId, showWelcome, loadHistory, sendQuestion, hasVerifiedEvidence, renderResult, cleanAnswer, renderAnswerStructure, extractRequestedDetails, openDetailsForm }; })();"), context);

(async () => {
  const api = context.testApi;
  const input = context.document.querySelector("#questionInput");
  input.value = "FIR";
  input.maxLength = 8000;
  context.document.querySelector("#micButton").listeners.click();
  assert.equal(recognizer.continuous, false);
  assert.equal(recognizer.lang, "hi-IN");
  recognizer.onresult({ results: [[{ transcript: "ki copy kaise milegi?" }]] });
  recognizer.onend();
  assert.equal(input.value, "FIR ki copy kaise milegi?");
  assert.equal(submissions.length, 0, "voice search waits for the user to send");
  input.value = "";
  assert.equal(api.cleanAnswer("1\\. Rent: \\_12000\\_"), "1. Rent: 12000");
  const documentNode = element();
  assert.equal(api.renderAnswerStructure(documentNode, "## Summary\nFacts\n\n> Rent 12000 (page 1)\n\n<script>unsafe</script>", { workflow_name: "document_question", allowed_actions: ["summarise it"] }, "english"), true);
  const documentBlocks = documentNode.querySelector(".answer-structure").children;
  assert.equal(documentBlocks[1].tagName, "blockquote");
  assert.equal(documentBlocks[1].textContent, "Rent 12000 (page 1)");
  assert.equal(documentBlocks[2].textContent, "<script>unsafe</script>", "document text must remain text, never HTML");
  assert.equal(documentBlocks[3].tagName, "button");
  const evidenceNode = element();
  api.renderAnswerStructure(evidenceNode, "Document evidence", { workflow_name: "document_question", citations: [{ document_id: "doc-evidence", page: "2" }, { document_id: "doc-evidence", page: "bad" }] }, "english");
  const evidenceBlocks = evidenceNode.querySelector(".answer-structure").children;
  assert.equal(evidenceBlocks.length, 2, "only actual numeric page evidence gets a viewer control");
  await evidenceBlocks[1].listeners.click();
  assert.ok(requests.some(url => url.startsWith("/documents/doc-evidence/original?")));
  assert.equal(evidenceBlocks.at(-1).tagName, "iframe");
  assert.ok(evidenceBlocks.at(-1).src.endsWith("#page=2"));
  assert.equal(api.state.sessionId, "", "reload must not invisibly reuse old draft session");
  assert.equal(sessionStorage.getItem("vakilsetu_session_id"), null);
  assert.equal(api.state.accessToken, "existing-auth-token");
  assert.equal(api.state.conversations[0].id, "old-rent-draft");
  assert.equal(api.ensureSessionId(), "fresh-session", "uploads must also use fresh scope");
  await api.loadHistory("old-rent-draft");
  assert.equal(api.state.sessionId, "old-rent-draft", "explicit history resume remains supported");
  assert.ok(requests.includes("/history?session_id=old-rent-draft"));
  const normalFetch = context.fetch;
  context.fetch = async () => ({ ok: false, status: 503 });
  await api.loadHistory("failed-history");
  assert.equal(api.state.sessionId, "old-rent-draft", "failed load must not select an unseen session");
  assert.equal(api.state.busy, false);
  context.fetch = normalFetch;
  api.state.documents = [{ document_id: "old-upload" }];
  api.showWelcome();
  assert.equal(api.state.sessionId, "");
  assert.equal(api.state.documents.length, 0, "new chat must not display previous uploads");
  for (const question of ["mujhe draft bnwana hai", "rent agreement banana hai", "makan kiraye par dena hai", "landlord name: Rajesh"]) {
    await api.sendQuestion(question);
    assert.equal(submissions.at(-1)?.question, question, "draft facts must reach backend with no state selected");
    assert.equal(submissions.at(-1).session_id, "fresh-session", "transport failure must retain retry scope");
  }
  const beforeEmergency = submissions.length;
  elements.get("#stateSelect").value = "MH";
  await api.sendQuestion("What is the stamp duty?");
  assert.equal(submissions.at(-1).selected_state_code, "MH");
  api.state.busy = true;
  const beforeBusy = submissions.length;
  await api.sendQuestion("duplicate click");
  assert.equal(submissions.length, beforeBusy);
  api.state.busy = false;
  await api.sendQuestion("immediate danger");
  assert.equal(submissions.length, beforeEmergency + 1, "urgent safety guidance must still run first");
  assert.equal(api.hasVerifiedEvidence({ answer: "hello", confidence: 1, sources: [] }), false);
  assert.equal(api.hasVerifiedEvidence({ draft: {}, sources: [{ verification_status: "verified" }] }), false);
  assert.equal(api.hasVerifiedEvidence({ sources: [{ verification_status: "verified" }, { verification_status: "pending" }] }), false);
  assert.equal(api.hasVerifiedEvidence({ sources: [{ verification_status: "verified" }] }), true);
  api.state.sessionId = "preview-session";
  for (const [language, labels] of Object.entries(locales)) {
    const requested = api.extractRequestedDetails("Native questionnaire", { draft: { missing_fields: ["name"], field_labels: { name: labels.role } } });
    assert.equal(requested[0], labels.role);
    api.openDetailsForm(requested, labels);
    assert.equal(elements.get("#detailsFields").children[0].children[0].dataset.label, labels.role);
    assert.equal(elements.get("#detailsDialog").querySelector("h2").textContent, labels.missing);
    const node = element();
    api.renderResult(node, { answer: "Original draft", sources: [], confidence: 1, draft: {
      stage: "preview", draft_id: "draft-preview", version: 2, document_language: language, ui_text: labels,
      sections: { "Facts of the Case": "Original body" }, section_labels: { "Facts of the Case": labels.review },
      fields: { name: "Original name", facts: "Original facts" },
      field_labels: { name: labels.role, facts: labels.outcome }, unresolved_fields: [],
      available_export_formats: ["pdf"], audit_findings: [{ excerpt: "Unconfirmed fee claim" }],
    } });
    const card = node.querySelector(".answer-structure").children[0];
    assert.equal(card.children[0].textContent, labels.review);
    const editor = card.children.find((child) => child.className === "draft-editor");
    assert.equal(editor.children[0].textContent, labels.edit);
    editor.children.find((child) => child.tagName === "label").children[0].value = "Updated name";
    const save = editor.children.find((child) => child.tagName === "button");
    assert.equal(save.textContent, labels.save);
    await save.listeners.click();
    assert.deepEqual(edits.at(-1).fields, { name: "Updated name" }, "save only changed fields, avoiding stale-field overwrites");
    assert.equal(edits.at(-1).target_language, language);
    assert.equal(node.querySelector(".message-content").textContent, "Updated draft");
    assert.equal(edits.at(-1).expected_version, 2);
    const newCard = node.querySelector(".answer-structure").children[0];
    const newEditor = newCard.children.find((child) => child.className === "draft-editor");
    const bodyLabel = newEditor.children.find((child) => child.tagName === "label" && child.textContent === labels.review);
    bodyLabel.children[0].value = "Manually edited body";
    await newEditor.children.find((child) => child.tagName === "button").listeners.click();
    assert.deepEqual(edits.at(-1).sections, { "Facts of the Case": "Manually edited body" });
    assert.equal(edits.at(-1).expected_version, 3);
    assert.equal(node.querySelector(".message-content").textContent, "Manually edited body");
    assert.ok(!node.querySelector(".answer-meta").children.some((child) => /Verified|confidence/.test(child.textContent || "")));
  }
  console.log("Frontend session regression passed: fresh reload, auth/history retained, explicit resume, upload reset.");
  console.log("Draft jurisdiction regression passed: empty State/UT never blocks draft facts; emergency handling retained.");
  console.log("Preview editor passed in all 24 language modes: localized controls, changed-field patches, evidence badges suppressed for workflow.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
