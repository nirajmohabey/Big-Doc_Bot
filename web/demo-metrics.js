// Keep Google scripts outside the conversation. Only send fixed page and action names.
const portfolio = "https://portfolio-niraj-mohabeys-projects.vercel.app";

function startDemoMetrics() {
  if (
    location.origin !== "https://big-doc-bot.vercel.app" ||
    !["/", "/conversations", "/recovery"].includes(location.pathname) ||
    navigator.doNotTrack === "1" ||
    navigator.globalPrivacyControl
  ) return;

  let clientId;
  try {
    const excluded = "portfolio.analytics.excluded";
    if (location.hash === "#analytics-excluded") sessionStorage.setItem(excluded, "1");
    if (sessionStorage.getItem(excluded) === "1" || localStorage.getItem(excluded) === "1") return;
    const key = "portfolio.demo.client";
    clientId = localStorage.getItem(key);
    if (!/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(clientId)) {
      clientId = crypto.randomUUID();
      localStorage.setItem(key, clientId);
    }
  } catch {
    return;
  }

  const path = location.pathname === "/recovery" ? "/recovery" : "/";
  const frame = document.createElement("iframe");
  // A zero-height frame can produce an automatic scroll event on load.
  frame.width = frame.height = "1";
  frame.className = "demo-metrics";
  frame.tabIndex = -1;
  frame.ariaHidden = "true";
  frame.title = "Anonymous demo statistics";
  frame.referrerPolicy = "no-referrer";
  frame.src = portfolio + "/demo-metrics.html";
  const pending = [];
  let ready = false;
  function send(message) {
    frame.contentWindow?.postMessage({ channel: "portfolio-demo-v1", ...message }, portfolio);
  }
  function record(action) {
    if (ready) send({ type: "action", action });
    else if (pending.length < 20) pending.push(action);
  }
  frame.addEventListener("load", () => {
    send({
      type: "open",
      clientId,
      path,
      fromPortfolio: document.referrer.startsWith(portfolio + "/"),
      internal: document.referrer.startsWith(location.origin + "/"),
    });
    ready = true;
    pending.splice(0).forEach(record);
  }, { once: true });
  document.body.appendChild(frame);

  if (path === "/recovery") {
    document.addEventListener("click", (event) => {
      const link = event.target.closest("a");
      if (link?.matches("#citations a")) record("open_citation");
      else if (link?.matches('a[href="/assets/recovery.json"]')) record("view_receipt");
      else if (link?.matches("footer a")) record("view_release");
    });
    return;
  }

  const byId = (id) => document.getElementById(id);
  function recordRequest(action) {
    if (byId("question").value.trim()) record(action);
  }
  byId("compose").addEventListener("submit", () => recordRequest("generate_draft"));
  byId("pause").addEventListener("click", () => recordRequest("pause_after_search"));
  byId("resume").addEventListener("click", () => record("resume_conversation"));
  byId("new").addEventListener("click", () => record("new_conversation"));
  byId("history").addEventListener("change", () => record("choose_conversation"));
  for (const button of document.querySelectorAll("[data-question]")) {
    button.addEventListener("click", () => record("select_example"));
  }
  byId("turns").addEventListener("toggle", (event) => {
    if (event.target.matches("details[open]")) record("open_citation");
  }, true);
}

startDemoMetrics();
