// Run with Playwright installed and api.conversation_app:app on localhost:8000.
// No analytics traffic or conversation API writes are needed.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const demo = "https://big-doc-bot.vercel.app";
const portfolio = "https://portfolio-niraj-mohabeys-projects.vercel.app";
const receiver = portfolio + "/demo-metrics.html";

async function check(browser, mode) {
  const ctx = await browser.newContext({ serviceWorkers: "block" });
  const page = await ctx.newPage();
  const origin = mode === "preview" ? "https://preview.invalid" : demo;
  let frames = 0;
  await ctx.route("**/*", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.href === receiver) {
      frames++;
      assert.equal(request.headers().referer, undefined);
      return route.fulfill({
        contentType: "text/html",
        body: "<script>window.events = []; onmessage = e => events.push(e.data)</script>",
      });
    }
    if (url.origin !== origin || request.method() !== "GET" || url.pathname.startsWith("/v1/"))
      return route.abort();
    if (mode === "blocked" && url.pathname === "/assets/demo-metrics.js") return route.abort();
    const response = await route.fetch({
      url: "http://127.0.0.1:8000" + url.pathname,
      maxRedirects: 0,
    });
    return route.fulfill({ response });
  });
  await ctx.addInitScript((mode) => {
    if (mode === "dnt") Object.defineProperty(navigator, "doNotTrack", { value: "1" });
    if (mode === "gpc") Object.defineProperty(navigator, "globalPrivacyControl", { value: true });
    if (mode === "excluded") localStorage.setItem("portfolio.analytics.excluded", "1");
  }, mode);
  let clientId;
  async function verify(path, internal, actions) {
    if (mode !== "enabled") {
      assert.equal(frames, 0, mode);
      return;
    }
    const frame = page.frame({ url: receiver });
    assert.ok(frame);
    await frame.waitForFunction((n) => window.events.length >= n, actions.length + 1);
    const events = await frame.evaluate(() => window.events);
    clientId ??= events[0].clientId;
    assert.match(clientId, /^[0-9a-f-]{36}$/);
    const channel = "portfolio-demo-v1";
    assert.deepEqual(events, [
      { channel, type: "open", path, clientId, internal, fromPortfolio: !internal },
      ...actions.map((action) => ({ channel, type: "action", action })),
    ]);
  }

  await page.goto(origin + "/?job=SECRET" + (mode === "fragment" ? "#analytics-excluded" : ""), {
    referer: portfolio + "/private",
  });
  await page.locator("#pause").click();
  await page.locator("[data-question]").first().click();
  assert.ok(await page.locator("#question").inputValue());
  await verify("/", false, ["select_example"]);
  await page.locator('a[href="/recovery"]').click();
  await page.locator("#status").filter({ hasText: "Recorded" }).waitFor();
  await page.locator('#citations a').first().evaluate((a) => {
    a.addEventListener("click", (event) => event.preventDefault(), { once: true });
    a.click();
  });
  await verify("/recovery", true, ["open_citation"]);
  await page.getByRole("link", { name: "Workspace", exact: true }).click();
  await page.locator("#new").click();
  await verify("/", true, ["new_conversation"]);
  await ctx.close();
}

(async () => {
  const browser = await chromium.launch();
  try {
    for (const mode of ["enabled", "preview", "excluded", "fragment", "dnt", "gpc", "blocked"]) {
      await check(browser, mode);
      console.log("PASS", mode);
    }
  } finally {
    await browser.close();
  }
})();
