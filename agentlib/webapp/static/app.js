"use strict";
// The chat page of agent_http. No libraries; text from the model is only ever put into the
// page as text nodes, never as HTML.

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const state = { me: null, chats: [], chat: null, busy: false, stream: null, live: null, panel: "", pending: [] };
const MAX_IMAGES = 4;

async function api(method, path, body) {
  const opt = { method, headers: {}, credentials: "same-origin" };
  if (method !== "GET") opt.headers["X-Agent"] = "1";
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  const res = await fetch("/api/" + path, opt);
  let data = {};
  try { data = await res.json(); } catch (e) { /* no body */ }
  if (res.status === 401 && path !== "login") { showLogin(); throw new Error("Please log in."); }
  if (!res.ok) throw new Error(data.error || "That did not work.");
  return data;
}

// --- Markdown, as page elements ---------------------------------------------------------------

function inline(parent, text) {
  const re = /(`+)([\s\S]+?)\1|\*\*([^\n]+?)\*\*|\*(?!\s)([^*\n]+?)\*(?!\w)|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/g;
  let at = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > at) parent.append(text.slice(at, m.index));
    if (m[1]) parent.append(el("code", "", m[2]));
    else if (m[3] !== undefined) { const b = el("strong"); inline(b, m[3]); parent.append(b); }
    else if (m[4] !== undefined) { const i = el("em"); inline(i, m[4]); parent.append(i); }
    else {
      const a = el("a", "", m[5] || m[7]);
      a.href = m[6] || m[7];
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      parent.append(a);
    }
    at = re.lastIndex;
  }
  if (at < text.length) parent.append(text.slice(at));
}

function cells(line) {
  return line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
}

function markdown(src) {
  const root = el("div", "text");
  const lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
  let i = 0;
  const isList = (l) => /^\s*([-*+]|\d+[.)])\s+/.test(l);
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^\s*(```|~~~)/);
    if (fence) {
      const body = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) body.push(lines[i++]);
      i++;
      const pre = el("pre");
      pre.append(el("code", "", body.join("\n")));
      root.append(pre);
    } else if (!line.trim()) {
      i++;
    } else if (/^#{1,6}\s/.test(line)) {
      const n = Math.min(4, line.match(/^#+/)[0].length);
      const h = el("h" + n);
      inline(h, line.replace(/^#+\s*/, "").replace(/\s*#+\s*$/, ""));
      root.append(h);
      i++;
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      root.append(el("hr"));
      i++;
    } else if (/^\s*>/.test(line)) {
      const body = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) body.push(lines[i++].replace(/^\s*>\s?/, ""));
      const q = el("blockquote");
      q.append(...markdown(body.join("\n")).childNodes);
      root.append(q);
    } else if (line.includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[i + 1])) {
      const table = el("table");
      const head = el("tr");
      for (const c of cells(line)) { const th = el("th"); inline(th, c); head.append(th); }
      table.append(head);
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const tr = el("tr");
        for (const c of cells(lines[i])) { const td = el("td"); inline(td, c); tr.append(td); }
        table.append(tr);
        i++;
      }
      root.append(table);
    } else if (isList(line)) {
      const ordered = /^\s*\d/.test(line);
      const list = el(ordered ? "ol" : "ul");
      const indent = line.match(/^\s*/)[0].length;
      while (i < lines.length && (isList(lines[i]) || (/^\s+\S/.test(lines[i]) && lines[i].match(/^\s*/)[0].length > indent))) {
        const cur = lines[i];
        if (isList(cur) && cur.match(/^\s*/)[0].length <= indent) {
          const li = el("li");
          inline(li, cur.replace(/^\s*([-*+]|\d+[.)])\s+/, ""));
          list.append(li);
          i++;
        } else {
          const sub = [];
          while (i < lines.length && lines[i].trim() && lines[i].match(/^\s*/)[0].length > indent) sub.push(lines[i++]);
          const cut = Math.min(...sub.map((s) => s.match(/^\s*/)[0].length));
          const inner = markdown(sub.map((s) => s.slice(cut)).join("\n"));
          (list.lastElementChild || list.appendChild(el("li"))).append(...inner.childNodes);
        }
      }
      root.append(list);
    } else {
      const body = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(```|~~~|#{1,6}\s|>)/.test(lines[i]) && !isList(lines[i])) body.push(lines[i++]);
      const p = el("p");
      body.forEach((b, k) => { if (k) p.append(el("br")); inline(p, b); });
      root.append(p);
    }
  }
  return root;
}

// --- a reply, from its parts ------------------------------------------------------------------

// The same folding as reduce_parts in chats.py.
function reduce(parts, ev) {
  const last = parts[parts.length - 1];
  const open = last && last.k === "text" && last.open;
  if (ev.t === "ans") {
    if (ev.new || !open) parts.push({ k: "text", text: ev.text || "", open: true });
    else last.text += ev.text || "";
  } else if (ev.t === "ans_set") {
    if (open) last.text = ev.text || "";
    else parts.push({ k: "text", text: ev.text || "", open: true });
  } else if (ev.t === "commit") {
    if (last && last.k === "text") delete last.open;
  } else if (ev.t === "reset") {
    if (open) parts.pop();
  } else if (ev.t === "out") {
    if (last && last.k === "out") last.text += ev.text || "";
    else parts.push({ k: "out", text: ev.text || "" });
  } else if (ev.t === "status" || ev.t === "note" || ev.t === "error") {
    if (last && last.k === "text") delete last.open;
    parts.push({ k: ev.t, text: ev.text || "" });
  } else if (ev.t === "page") {
    if (last && last.k === "text") delete last.open;
    for (let i = parts.length - 1; i >= 0; i--) if (parts[i].k === "page" && parts[i].slug === ev.slug) parts.splice(i, 1);
    parts.push({ k: "page", text: ev.text || "", slug: ev.slug || "", url: ev.url || "" });
  }
}

async function copyLink(url, button) {
  const full = new URL(url, location.href).href;
  try {
    await navigator.clipboard.writeText(full);
    const was = button.textContent;
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = was; }, 1500);
  } catch (e) { prompt("Copy this link", full); }
}

// A published page, as a link to open and a button that copies the link for a text message.
function pageLinks(page) {
  const open = el("a", "", "Open");
  open.href = /^\/p\/[a-z0-9-]+\/$/.test(page.url || "") ? page.url : "#";
  open.target = "_blank";
  open.rel = "noopener";
  const copy = el("button", "", "Copy link");
  copy.type = "button";
  copy.addEventListener("click", () => copyLink(open.href, copy));
  return [open, copy];
}

function renderParts(box, parts, working) {
  box.replaceChildren();
  let steps = null;
  for (const p of parts) {
    if (!String(p.text || "").trim()) continue;
    if (p.k === "status") {
      if (!steps) { steps = el("div", "steps"); box.append(steps); }
      steps.append(el("div", "", p.text));
      continue;
    }
    steps = null;
    if (p.k === "text") box.append(markdown(p.text));
    else if (p.k === "out") box.append(el("div", "part-out", p.text.replace(/\n+$/, "")));
    else if (p.k === "note") box.append(el("div", "part-note", "You added: " + p.text));
    else if (p.k === "error") box.append(el("div", "part-error", p.text));
    else if (p.k === "page") {
      const card = el("div", "part-page");
      card.append(el("strong", "", p.text), ...pageLinks(p));
      box.append(card);
    }
  }
  if (working) box.append(el("div", "working", working));
}

function addMessage(m) {
  const box = $("messages");
  const hello = box.querySelector(".hello");
  if (hello) hello.remove();
  let node;
  if (m.role === "user") {
    node = el("div", "msg user" + (m.note ? " note" : ""));
    if (m.images && m.images.length) {
      const pics = el("div", "pics");
      for (const name of m.images) {
        const img = el("img");
        img.alt = "A picture you sent";
        // A picture just sent is shown from what the page holds; an older one comes from the server.
        img.src = name.startsWith("data:") ? name : `/api/chats/${state.chat.id}/images/${encodeURIComponent(name)}`;
        img.addEventListener("load", () => { if (nearBottom()) toBottom(); });
        pics.append(img);
      }
      node.append(pics);
    }
    if (m.text) node.append(m.text);
  } else {
    node = el("div", "msg assistant");
    renderParts(node, m.parts || [], "");
    if (!m.live && node.querySelector(".text")) {
      const tools = el("div", "msg-tools");
      const print = el("button", "", "Print");
      print.type = "button";
      print.addEventListener("click", () => printMessage(node, m.ts));
      tools.append(print);
      node.append(tools);
    }
  }
  box.append(node);
  return node;
}

// Print one reply by itself: the print sheet of the phone or computer does the rest
// (a printer, or a PDF). The page's print styles show only the marked reply.
function printMessage(node, ts) {
  const when = new Date(ts ? ts * 1000 : Date.now()).toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" });
  const head = el("div", "print-head");
  head.append(el("strong", "", state.chat ? state.chat.title : "Chat"), el("span", "", when));
  node.prepend(head);
  node.classList.add("printing");
  document.body.classList.add("print-one");
  const done = () => {
    window.removeEventListener("afterprint", done);
    head.remove();
    node.classList.remove("printing");
    document.body.classList.remove("print-one");
  };
  window.addEventListener("afterprint", done);
  window.print();
}

function nearBottom() {
  const box = $("messages");
  return box.scrollHeight - box.scrollTop - box.clientHeight < 120;
}
function toBottom() { const box = $("messages"); box.scrollTop = box.scrollHeight; }

// --- screens ------------------------------------------------------------------------------------

function showLogin() {
  closeStream();
  $("app").hidden = true;
  $("login").hidden = false;
  $("login-name").focus();
}

function setBusy(busy) {
  state.busy = busy;
  $("stop").hidden = !busy;
  $("send").textContent = busy ? "Add" : "Send";
  $("input").placeholder = busy ? "Add something to this request" : "Ask anything";
}

function renderChats() {
  const list = $("chat-list");
  list.replaceChildren();
  if (!state.chats.length) list.append(el("div", "empty", "No chats yet."));
  for (const c of state.chats) {
    const b = el("button", (state.chat && state.chat.id === c.id ? "current" : "") + (c.busy ? " busy" : ""), c.title);
    b.type = "button";
    b.addEventListener("click", () => openChat(c.id));
    list.append(b);
  }
}

async function loadChats() {
  state.chats = (await api("GET", "chats")).chats;
  renderChats();
}

function showPanel(name) {
  state.panel = name;
  $("panel").hidden = !name;
  $("messages").hidden = !!name;
  $("composer").hidden = !!name;
  $("pending").hidden = !!name || !state.pending.length;
  document.body.classList.remove("side-open");
  $("shade").hidden = true;
}

function setTitle() {
  const t = state.chat ? state.chat.title : "New chat";
  $("title").textContent = t;
  document.title = t;
  $("rename").hidden = $("delete").hidden = !state.chat;
}

function newChat() {
  closeStream();
  state.chat = null;
  state.live = null;
  setBusy(false);
  showPanel("");
  $("messages").replaceChildren(el("p", "hello", "What would you like to talk about?"));
  setTitle();
  renderChats();
  $("input").focus();
}

async function openChat(id) {
  closeStream();
  showPanel("");
  const data = await api("GET", "chats/" + id);
  state.chat = data.chat;
  state.live = null;
  const box = $("messages");
  box.replaceChildren();
  let msgs = data.messages;
  // While a request is being worked on, its question is in the log and its reply is in the stream.
  for (const m of msgs) addMessage(m);
  if (!msgs.length && !data.busy) box.append(el("p", "hello", "What would you like to talk about?"));
  setTitle();
  renderChats();
  setBusy(data.busy);
  toBottom();
  if (data.busy) openStream(data.turn);
}

function closeStream() {
  if (state.stream) { state.stream.close(); state.stream = null; }
}

function openStream(turn) {
  closeStream();
  const id = state.chat.id;
  const live = { parts: [], node: null, thinking: false, waiting: false, seen: 0, made: 0 };
  state.live = live;
  const draw = () => {
    const stick = nearBottom();
    if (!live.node) live.node = addMessage({ role: "assistant", parts: [], live: true });
    const last = live.parts[live.parts.length - 1];
    const writing = last && last.k === "text" && last.open;
    let word = live.waiting ? "Waiting for the model" : live.thinking ? "Thinking" : writing ? "" : "Working";
    // A sign that work is going on while there is nothing to read yet: how much the model has
    // produced in this request, as words (a token is about three quarters of one).
    const words = Math.round(live.made * 0.75 / 10) * 10;
    if (word && !live.waiting && words >= 20) word += ` · about ${words.toLocaleString()} words so far`;
    renderParts(live.node, live.parts, word);
    if (stick) toBottom();
  };
  let scheduled = false;
  const later = () => { if (!scheduled) { scheduled = true; requestAnimationFrame(() => { scheduled = false; draw(); }); } };
  const es = new EventSource(`/api/chats/${id}/events?turn=${turn}&after=0`);
  state.stream = es;
  draw();
  es.onmessage = (msg) => {
    if (state.stream !== es) return;
    const ev = JSON.parse(msg.data);
    if (ev.i && ev.i <= live.seen) return;  // sent again after the connection was remade
    if (ev.i) live.seen = ev.i;
    if (ev.t === "reload" || ev.t === "done") {
      closeStream();
      openChat(id).then(loadChats).catch(() => {});
      return;
    }
    if (ev.t === "think") live.thinking = true;
    else if (ev.t === "think_done") live.thinking = false;
    else if (ev.t === "wait") live.waiting = true;
    else if (ev.t === "go") live.waiting = false;
    else if (ev.t === "made") live.made = ev.n;
    else if (ev.t === "title") { state.chat.title = ev.title; setTitle(); loadChats().catch(() => {}); }
    else if (ev.t === "user" || ev.t === "queued") { /* already on the page */ }
    else { live.thinking = false; reduce(live.parts, ev); }
    later();
  };
  es.onerror = () => {
    // The browser makes the connection again by itself; if we were logged out, say so.
    if (es.readyState === EventSource.CLOSED && state.stream === es) {
      closeStream();
      setTimeout(() => { if (state.chat && state.chat.id === id) openChat(id).catch(() => {}); }, 1500);
    }
  };
}

// --- pictures -----------------------------------------------------------------------------------

// A picture as a JPEG no larger than 1600 pixels on its long side: what a phone camera makes
// is many times that, and the model sees no more for it.
function shrink(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, 1600 / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(img.naturalWidth * scale));
      c.height = Math.max(1, Math.round(img.naturalHeight * scale));
      const g = c.getContext("2d");
      g.fillStyle = "#fff";
      g.fillRect(0, 0, c.width, c.height);
      g.drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      resolve(c.toDataURL("image/jpeg", 0.85));
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("That picture could not be read.")); };
    img.src = url;
  });
}

function renderPending() {
  keepEnd(drawPending);
}

function drawPending() {
  const box = $("pending");
  box.replaceChildren();
  box.hidden = !state.pending.length;
  state.pending.forEach((data, i) => {
    const pic = el("div", "pic");
    const img = el("img");
    img.src = data;
    img.alt = "A picture to send";
    const drop = el("button", "", "×");
    drop.type = "button";
    drop.setAttribute("aria-label", "Do not send this picture");
    drop.addEventListener("click", () => { state.pending.splice(i, 1); renderPending(); });
    pic.append(img, drop);
    box.append(pic);
  });
}

async function addPictures(files) {
  for (const f of files) {
    if (!f.type.startsWith("image/")) continue;
    if (state.pending.length >= MAX_IMAGES) { alert(`At most ${MAX_IMAGES} pictures can be sent with one message.`); break; }
    try { state.pending.push(await shrink(f)); } catch (e) { alert(e.message); }
  }
  renderPending();
}

async function send(text, images) {
  const input = $("input");
  const body = images.length ? { text, images } : { text };
  try {
    if (!state.chat) {
      $("messages").replaceChildren();
      addMessage({ role: "user", text, images });
      toBottom();
      const data = await api("POST", "chats", body);
      state.chat = data.chat;
      setTitle();
      setBusy(true);
      openStream(1);
      loadChats().catch(() => {});
      return;
    }
    const wasBusy = state.busy;
    const live = state.live;
    const data = await api("POST", `chats/${state.chat.id}/send`, body);
    if (data.how === "note") {
      // The reply being written stays last on the page; the note goes above it.
      const node = el("div", "msg user note", text);
      if (wasBusy && live && live.node) live.node.before(node);
      else $("messages").append(node);
    } else {
      addMessage({ role: "user", text, images });
      toBottom();
      setBusy(true);
      const turn = (await api("GET", "chats/" + state.chat.id)).turn;
      openStream(turn);
    }
  } catch (e) {
    input.value = text;
    state.pending = images;
    renderPending();
    grow();
    alert(e.message);
  }
}

// Run something that changes how tall the message box area is, keeping the same end of the
// chat in view: the chat's area shrinks from the bottom, which would otherwise hide its last lines.
function keepEnd(change) {
  const box = $("messages");
  const gap = box.scrollHeight - box.scrollTop - box.clientHeight;
  change();
  box.scrollTop = box.scrollHeight - box.clientHeight - gap;
}

function grow() {
  const t = $("input");
  keepEnd(() => {
    t.style.height = "auto";
    t.style.height = Math.min(t.scrollHeight, window.innerHeight * 0.4) + "px";
  });
}

// --- the two panels -----------------------------------------------------------------------------

async function memoryPanel() {
  showPanel("memory");
  const p = $("panel");
  p.replaceChildren(el("h2", "", "What I remember about you"));
  p.append(el("p", "hint", "These notes are read at the start of every new chat. You can change or delete anything here."));
  const area = el("textarea");
  area.setAttribute("aria-label", "What I remember about you");
  area.value = (await api("GET", "memory")).text;
  const row = el("div", "row");
  const save = el("button", "primary", "Save");
  const back = el("button", "", "Back");
  const note = el("span", "hint");
  save.type = back.type = "button";
  save.addEventListener("click", async () => {
    try { await api("PUT", "memory", { text: area.value }); note.textContent = "Saved."; }
    catch (e) { note.textContent = e.message; }
  });
  back.addEventListener("click", () => showPanel(""));
  row.append(save, back, note);
  p.append(area, row);
}

function pageRow(page, after) {
  const row = el("div", "page-row");
  const name = el("div", "name");
  name.append(el("div", "", page.title));
  const when = new Date(page.updated * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  name.append(el("div", "hint", `Published ${when}` + (page.asks_this_hour ? ` · asked the assistant ${page.asks_this_hour} time(s) this hour` : "")));
  const del = el("button", "", "Delete");
  del.type = "button";
  del.addEventListener("click", async () => {
    if (!confirm(`Delete the page “${page.title}”? Its link will stop working, and what it saved is deleted. The files it was made from stay.`)) return;
    try { await api("DELETE", "pages/" + page.slug); after(); } catch (e) { alert(e.message); }
  });
  row.append(name, ...pageLinks(page), del);
  return row;
}

async function pagesPanel() {
  showPanel("pages");
  const p = $("panel");
  const pages = (await api("GET", "pages")).pages;
  p.replaceChildren(el("h2", "", "My pages"));
  p.append(el("p", "hint", pages.length
    ? "Pages and apps made in your chats. Anyone you send a link to can open that page."
    : "Nothing yet. Ask in a chat for an app or a page, for example “make me an app to practise my times tables”."));
  for (const page of pages) p.append(pageRow(page, () => pagesPanel().catch(() => {})));
  const row = el("div", "row");
  const back = el("button", "", "Back");
  back.type = "button";
  back.addEventListener("click", () => showPanel(""));
  row.append(back);
  p.append(row);
}

async function everyonePanel() {
  showPanel("everyone");
  const p = $("panel");
  const data = await api("GET", "everyone");
  p.replaceChildren(el("h2", "", "Everyone"));
  p.append(el("p", "hint", `A page may ask the assistant ${data.asks_per_hour} times an hour.`));
  for (const person of data.people) {
    p.append(el("h3", "", person.name + (person.owner ? " (owner)" : "")));
    const t = person.today || {};
    p.append(el("div", "hint", `${person.chats} chat(s). Today: ${t.requests || 0} request(s) in chats, ${t.page_asks || 0} question(s) from pages.`));
    for (const page of person.pages) p.append(pageRow(page, () => everyonePanel().catch(() => {})));
  }
  const row = el("div", "row");
  const back = el("button", "", "Back");
  back.type = "button";
  back.addEventListener("click", () => showPanel(""));
  row.append(back);
  p.append(row);
}

function passwordPanel() {
  showPanel("password");
  const p = $("panel");
  p.replaceChildren(el("h2", "", "Change password"));
  const mk = (label, auto) => {
    const l = el("label", "", label);
    const i = el("input");
    i.type = "password";
    i.autocomplete = auto;
    l.append(i);
    p.append(l);
    return i;
  };
  const old = mk("Current password", "current-password");
  const neu = mk("New password (12 characters or more)", "new-password");
  const row = el("div", "row");
  const save = el("button", "primary", "Change");
  const back = el("button", "", "Back");
  const note = el("span", "hint");
  save.type = back.type = "button";
  save.addEventListener("click", async () => {
    try {
      await api("POST", "password", { old: old.value, new: neu.value });
      old.value = neu.value = "";
      note.textContent = "Changed. Other devices have been logged out.";
    } catch (e) { note.textContent = e.message; }
  });
  back.addEventListener("click", () => showPanel(""));
  row.append(save, back, note);
  p.append(row);
}

// --- wiring -------------------------------------------------------------------------------------

async function start() {
  try {
    state.me = await api("GET", "me");
  } catch (e) { return; }
  $("login").hidden = true;
  $("app").hidden = false;
  $("who").textContent = state.me.name;
  $("open-everyone").hidden = !state.me.owner;
  newChat();
  await loadChats();
}

$("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("login-error").textContent = "";
  try {
    await api("POST", "login", { name: $("login-name").value, password: $("login-password").value });
    $("login-password").value = "";
    start();
  } catch (err) { $("login-error").textContent = err.message; }
});

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("input").value.trim();
  const images = state.pending;
  if (!text && !images.length) return;
  if (images.length && state.busy) { alert("A picture cannot be added while a reply is being written. Send it afterwards."); return; }
  $("input").value = "";
  state.pending = [];
  renderPending();
  grow();
  send(text, images);
});
$("attach").addEventListener("click", () => $("pick").click());
$("pick").addEventListener("change", () => { addPictures([...$("pick").files]).then(() => { $("pick").value = ""; }); });
$("input").addEventListener("paste", (e) => {
  const files = [...((e.clipboardData && e.clipboardData.files) || [])].filter((f) => f.type.startsWith("image/"));
  if (files.length) { e.preventDefault(); addPictures(files); }
});
$("input").addEventListener("input", grow);
$("input").addEventListener("keydown", (e) => {
  // Enter sends on a keyboard; on a phone the Return key makes a new line and the button sends.
  const phone = window.matchMedia("(pointer: coarse)").matches;
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !phone) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});
$("stop").addEventListener("click", () => { if (state.chat) api("POST", `chats/${state.chat.id}/stop`).catch(() => {}); });
$("new-chat").addEventListener("click", newChat);
$("open-memory").addEventListener("click", () => memoryPanel().catch((e) => alert(e.message)));
$("open-pages").addEventListener("click", () => pagesPanel().catch((e) => alert(e.message)));
$("open-everyone").addEventListener("click", () => { $("account").open = false; everyonePanel().catch((e) => alert(e.message)); });
$("open-password").addEventListener("click", () => { $("account").open = false; passwordPanel(); });
$("logout").addEventListener("click", async () => { $("account").open = false; await api("POST", "logout").catch(() => {}); showLogin(); });
$("menu").addEventListener("click", () => { document.body.classList.add("side-open"); $("shade").hidden = false; });
$("shade").addEventListener("click", () => { document.body.classList.remove("side-open"); $("shade").hidden = true; });
$("rename").addEventListener("click", async () => {
  const title = prompt("Name this chat", state.chat.title);
  if (!title || !title.trim()) return;
  try {
    state.chat = (await api("POST", `chats/${state.chat.id}/title`, { title })).chat;
    setTitle();
    await loadChats();
  } catch (e) { alert(e.message); }
});
$("delete").addEventListener("click", async () => {
  if (!confirm(`Delete “${state.chat.title}”? This cannot be undone.`)) return;
  try {
    await api("DELETE", "chats/" + state.chat.id);
    newChat();
    await loadChats();
  } catch (e) { alert(e.message); }
});
document.addEventListener("visibilitychange", () => {
  // A phone drops the connection while the page is in the background: catch up on return.
  if (!document.hidden && state.chat && !state.panel) openChat(state.chat.id).catch(() => {});
});

start();
