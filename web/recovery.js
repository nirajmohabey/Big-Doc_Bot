const outcomes = document.getElementById("outcomes");
const citations = document.getElementById("citations");
async function show() {
  const response = await fetch("/assets/recovery.json");
  if (!response.ok) throw new Error("Recovery receipt unavailable");
  const run = await response.json();
  const measurements = [
    ["Interrupted worker", run.workers.first + " · " + run.workers.termination],
    ["Replacement worker", run.workers.second],
    ["Search results after redelivery", run.tool_results_after_redelivery],
    ["Drafts for the interrupted turn", run.drafts_after_recovery],
    ["Conversation turns after the follow-up", run.durable_turns],
  ];
  for (const [label, value] of measurements) {
    const title = document.createElement("dt");
    const result = document.createElement("dd");
    title.textContent = label;
    result.textContent = value;
    outcomes.append(title, result);
  }
  for (const cite of run.followup_citations) {
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.textContent =
      cite.relpath + " · lines " + cite.start_line + "–" + cite.end_line;
    link.href = cite.source_url;
    item.append(link);
    citations.append(item);
  }
  document.getElementById("status").textContent =
    "Recorded on " +
    run.verified_at.slice(0, 10) +
    " using " +
    run.runtime +
    " and " +
    run.storage +
    ".";
}
show().catch(() => {
  document.getElementById("status").textContent =
    "The test receipt could not be loaded. Refresh the page to try again.";
});
