const $ = (id) => document.getElementById(id);
const storageKey = "bigdoc.conversations.v1";
const stageNames = [
  "Queued",
  "Search saved",
  "Citations saved",
  "Draft complete",
];
const requestedJob = new URLSearchParams(location.search).get("job");
const fixtureLink = $("repo-link").href,
  fixtureDescription = $("repo-description").textContent;
let state = null,
  active = null,
  busy = false;
function accounts() {
  return JSON.parse(localStorage.getItem(storageKey) || "{}");
}
function save(account) {
  const all = accounts();
  all[account.id] = account;
  localStorage.setItem(storageKey, JSON.stringify(all));
  sessionStorage.setItem("bigdoc.active", account.id);
  localStorage.setItem("bigdoc.latest", account.id);
}
function makeAccount() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const token = btoa(String.fromCharCode(...bytes))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
  return {
    id: crypto.randomUUID(),
    token,
    label: "Untitled conversation",
    jobId: requestedJob,
  };
}
function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function tell(text) {
  $("message").textContent = text;
}
function sessionPath() {
  return "/v1/conversations/" + active.id;
}
async function api(url, body, authenticated = true) {
  const headers = {};
  if (authenticated) headers.Authorization = "Bearer " + active.token;
  else if (active.jobId) {
    const key = $("analysis-key").value;
    if (!key) throw new Error("Enter your analysis key to open this job.");
    headers["X-Analysis-Key"] = key;
  }
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch(url, {
    method: body ? "POST" : "GET",
    headers,
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store",
    signal: AbortSignal.timeout(25000),
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    const message =
      typeof problem.detail === "string"
        ? problem.detail
        : "The request could not be completed.";
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return response.json();
}
function formatDraft(text) {
  const answer = node("div", undefined, "answer");
  for (const [index, part] of text.split(/^```[^\n]*$/m).entries()) {
    if (index % 2) {
      answer.append(node("pre", part.replace(/^\n|\n$/g, "")));
    } else {
      for (const [i, span] of part.split("`").entries())
        answer.append(i % 2 ? node("code", span) : document.createTextNode(span));
    }
  }
  return answer;
}
function citation(c, owner) {
  const details = node("details"),
    title = node(
      "summary",
      c.relpath + (c.line_basis === "extracted notebook code" ? " · extracted code lines " : " · lines ") + c.start_line + "–" + c.end_line,
    );
  details.append(title);
  details.addEventListener("toggle", async () => {
    if (!details.open || details.dataset.loading) return;
    details.dataset.loading = "1";
    try {
      const result = await api(
        "/v1/conversations/" +
          owner.id +
          "/source?" +
          new URLSearchParams({ chunk_id: c.chunk_id }),
      );
      if (result.revision !== c.revision || result.chunk_id !== c.chunk_id)
        throw new Error("The saved source revision differs.");
      details.append(node("pre", result.excerpt));
      if (result.source_url) {
        const a = node("a", "Open pinned source on GitHub ↗");
        a.href = result.source_url;
        details.append(a);
      }
    } catch {
      details.append(
        node("p", "This source could not be opened. Reload to try again."),
      );
    }
  });
  return details;
}
function render() {
  const turns = state?.turns || [],
    last = turns.at(-1),
    pending = last && last.status !== "completed";
  $("session-status").textContent = pending
    ? stageNames[last.checkpoint]
    : last
      ? "Draft saved"
      : "New session";
  const job = active?.jobId || (!active && requestedJob);
  $("analysis-key-label").hidden = !job || !!active?.created;
  const [first, second] = $("compose").querySelectorAll("[data-question]");
  first.textContent = job ? "Summarize the repository" : "Explain the pipeline";
  first.dataset.question = job
    ? "Summarize the repository."
    : "How does process_payload use the checksum?";
  second.textContent = job ? "Document the functions" : "Explain the checksum";
  second.dataset.question = job
    ? "Which functions are documented?"
    : "What does compute_checksum return?";
  $("question").placeholder = first.dataset.question;
  $("revision").textContent = (
    state?.revision || (job ? "Awaiting snapshot" : "8e924362")
  ).slice(0, job && !state ? 18 : 8);
  $("repo-link").textContent = job
    ? state?.repository || "Completed analysis job"
    : "Big-Doc_Bot / golden_repo ↗";
  if (job) $("repo-link").removeAttribute("href");
  else $("repo-link").href = fixtureLink;
  $("repo-description").textContent = job
    ? "This conversation reads the saved source snapshot from analysis job " +
      job +
      "."
    : fixtureDescription;
  $("compose").hidden = !!pending;
  $("followup").hidden = !last;
  $("recovery").hidden = !pending;
  $("pending-copy").textContent = pending
    ? "Saved through checkpoint " +
      last.checkpoint +
      " of 3. You can leave this page now."
    : "";
  [...$("checkpoints").children].forEach((el, i) =>
    el.classList.toggle("done", i < (last?.checkpoint || 0)),
  );
  $("turns").replaceChildren(
    ...turns.map((turn, i) => {
      const article = node("article", undefined, "turn");
      article.append(
        node("small", "Turn " + (i + 1) + " · " + stageNames[turn.checkpoint]),
        node("h3", turn.question),
      );
      if (turn.draft)
        article.append(
          formatDraft(turn.draft.text),
          ...turn.draft.citations.map((c) => citation(c, active)),
        );
      return article;
    }),
  );
  $("history").replaceChildren(
    new Option("New conversation", ""),
    ...Object.values(accounts())
      .reverse()
      .map((s) => new Option(s.label, s.id)),
  );
  $("history").value = active?.id || "";
}
async function working(fn) {
  if (busy) return;
  busy = true;
  const controls = document.querySelectorAll("button,select,textarea");
  controls.forEach((el) => (el.disabled = true));
  try {
    await fn();
  } catch (error) {
    if (error.status === 404)
      tell(
        "This saved conversation is unavailable or has expired. Choose New conversation to begin again.",
      );
    else
      tell(
        error.name === "TimeoutError" || error instanceof TypeError
          ? "Connection interrupted. Reload or retry to continue from the saved checkpoint."
          : error.message,
      );
  } finally {
    busy = false;
    controls.forEach((el) => (el.disabled = false));
  }
}
async function reopen() {
  state = null;
  render();
  if (!active) {
    tell("");
    return;
  }
  if (active.pending && !active.created) await createRemote();
  state = await api(sessionPath());
  if (active.pending) {
    const known = state.turns.some(
      (t) => t.request_key === active.pending.request_key,
    );
    if (!known) state = await api(sessionPath() + "/turns", active.pending);
    delete active.pending;
    save(active);
  }
  render();
  tell(
    state.turns.length
      ? "Conversation restored from its saved checkpoints."
      : "",
  );
}
async function createRemote() {
  const endpoint = active.jobId
    ? "/v1/jobs/" + encodeURIComponent(active.jobId) + "/conversation"
    : "/v1/conversations";
  state = await api(
    endpoint,
    { session_id: active.id, token: active.token },
    false,
  );
  $("analysis-key").value = "";
  active.created = true;
  save(active);
}
async function proceed(pauseAtSearch) {
  let turn = state.turns.at(-1);
  while (turn.status !== "completed") {
    const expected = turn.checkpoint;
    tell(
      [
        "Searching the saved repository…",
        "Reading cited lines…",
        "Assembling the documentation draft…",
      ][expected],
    );
    state = await api(sessionPath() + "/turns/" + turn.turn_id + "/step", {
      expected_checkpoint: expected,
    });
    turn = state.turns.at(-1);
    render();
    if (pauseAtSearch && turn.checkpoint === 1) {
      tell("Search saved. Reload now, or resume when you’re ready.");
      return;
    }
    if (turn.checkpoint <= expected)
      throw new Error(
        "Checkpoint did not advance. Reload to reopen the saved turn.",
      );
  }
  tell("Draft saved. You can ask a follow-up about these lines.");
}
async function submit(pauseAtSearch) {
  const question = $("question").value.trim();
  if (!question) {
    $("question").focus();
    $("question").reportValidity();
    return;
  }
  await working(async () => {
    if (!active) active = makeAccount();
    if (!active.pending)
      active.pending = { request_key: crypto.randomUUID(), question };
    if (active.label === "Untitled conversation")
      active.label = active.pending.question.slice(0, 54);
    save(active);
    if (!active.created) await createRemote();
    state = await api(sessionPath() + "/turns", active.pending);
    delete active.pending;
    save(active);
    $("question").value = "";
    render();
    await proceed(pauseAtSearch);
  });
}
$("compose").addEventListener("submit", (event) => {
  event.preventDefault();
  submit(false);
});
$("pause").addEventListener("click", () => submit(true));
$("resume").addEventListener("click", () =>
  working(async () => {
    state = await api(sessionPath());
    await proceed(false);
  }),
);
document.querySelectorAll("[data-question]").forEach((button) =>
  button.addEventListener("click", () => {
    $("question").value = button.dataset.question;
    $("question").focus();
  }),
);
function select(id) {
  active = accounts()[id] || null;
  sessionStorage.setItem("bigdoc.active", id);
  localStorage.setItem("bigdoc.latest", id);
  $("question").value = "";
  return working(reopen);
}
$("history").addEventListener("change", () => select($("history").value));
$("new").addEventListener("click", () => select(""));
try {
  const saved =
    sessionStorage.getItem("bigdoc.active") ??
    localStorage.getItem("bigdoc.latest") ??
    "";
  const selected =
    requestedJob && accounts()[saved]?.jobId !== requestedJob
      ? Object.values(accounts())
          .reverse()
          .find((s) => s.jobId === requestedJob)?.id
      : saved;
  select(selected || "");
} catch {
  tell("Enable browser storage to create and reopen a private conversation.");
}
