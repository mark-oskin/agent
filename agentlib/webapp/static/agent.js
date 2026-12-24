"use strict";
// For pages published from agent_http: include with <script src="/p/agent.js"></script>.
//   await agent.ask("question")        the assistant's answer, as text (it may search the web)
//   await agent.askJSON("question")    the same, with the JSON in the answer parsed
//   await agent.save("key", value)     keep a value (any JSON) with this page
//   await agent.load("key", fallback)  read it back; everyone who opens the page shares it
(function () {
  const base = location.pathname.replace(/^(\/p\/[^/]+).*$/, "$1");
  async function call(method, path, body) {
    const opt = { method, credentials: "omit" };
    if (body !== undefined) {
      opt.headers = { "Content-Type": "application/json" };
      opt.body = JSON.stringify(body);
    }
    const res = await fetch(base + path, opt);
    let data = {};
    try { data = await res.json(); } catch (e) { /* no body */ }
    if (!res.ok) throw new Error(data.error || "That did not work.");
    return data;
  }
  async function ask(prompt, options) {
    const job = await call("POST", "/_ask", { prompt: String(prompt), web: !(options && options.web === false) });
    for (;;) {
      const got = await call("GET", "/_ask/" + job.id);
      if (got.done) {
        if (got.error) throw new Error(got.error);
        return got.text;
      }
    }
  }
  async function askJSON(prompt, options) {
    const text = await ask(prompt + "\n\nReply with JSON only, no other text.", options);
    const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/);
    const body = fenced ? fenced[1] : text;
    const from = body.search(/[[{]/);
    const to = Math.max(body.lastIndexOf("}"), body.lastIndexOf("]"));
    return JSON.parse(from >= 0 && to > from ? body.slice(from, to + 1) : body);
  }
  async function save(key, value) {
    await call("PUT", "/_data/" + encodeURIComponent(key), { value: value === undefined ? null : value });
  }
  async function load(key, fallback) {
    const got = await call("GET", "/_data/" + encodeURIComponent(key));
    return got.value === undefined || got.value === null ? (fallback === undefined ? null : fallback) : got.value;
  }
  window.agent = { ask, askJSON, save, load };
})();
