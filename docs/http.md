---
title: Web chat for several people (agent_http)
description: A chat page served from your computer, with a login, separate chats, files and memory for each person, pictures, and pages and small apps the model builds and hosts.
---

# Web chat for several people (`agent_http`)

`agent_http` serves a chat page from the computer the model runs on. Each person logs in and has their own chats, their own files and their own memory. They can send pictures, and ask for a page or a small app, which the server then hosts at a link they can text to someone. It is meant for a household: people who want to type a question and read an answer, on a phone or a computer, without learning the agent's commands.

```text
agent_http.py ~/family adduser mark --owner
agent_http.py ~/family adduser robin
agent_http.py ~/family
```

Then open `http://127.0.0.1:8080/`. On an iPhone, "Add to Home Screen" gives the page its own icon.

It uses only Python's standard library; there is nothing extra to install.

## What a person sees

- **Chats.** A list of their chats, each named by the model after the first exchange. A chat can be renamed or deleted.
- **A reply as it is written**, with a line for each thing the model does on the way ("Searching the web for …", "Reading …").
- **Stop**, and **Add**: while the model works, what you send is added to the request, and the model reads it at its next step.
- **Print**, under each reply: the print sheet of the phone or computer opens with that reply alone, laid out for paper, with the chat's title and the date at the top. From there it goes to a printer or is saved as a PDF.
- **Pictures.** The ＋ button beside the message box takes a photo or picks one (on a computer, a picture can also be pasted). Up to four go with one message. See [Pictures](#pictures).
- **My pages.** The pages and apps made in their chats, each with Open, Copy link and Delete. See [Pages and apps](#pages-and-apps).
- **What I remember.** The notes the assistant keeps about them, which they can read, change and delete. See [the memory extension](memory-extension.md); `agent_http` starts it for every chat.

Nobody sees anyone else's chats, files or memory.

## Owners and members

| | Owner (`adduser NAME --owner`) | Member (`adduser NAME`) |
| --- | --- | --- |
| Tools | Every tool the agent has, including the shell, except starting other agents (that needs `agent_tui`) | Web search, reading web pages, files in their own folder, publishing a page, and a browser with no window |
| Files | Start in their folder, or in `--dir PATH`; can go anywhere | Only `DIR/users/NAME/files`, links followed |
| Web pages and the browser | Any address; the browser follows the owner's settings | Public addresses only: not this computer, not the home network |
| Slash commands and `!` | Work as in the REPL | Not commands: the line is sent to the model as text |
| Model and settings | `/set` works | Cannot be changed; the model is the one the server was started with |

A member's limits hold because their sessions have no tool that runs code. They are checks on the tools, not a wall around a shell, so do not expect them to hold for an owner.

An owner's login is a login to your computer: that account can run any command. Give it a long password, and keep the number of owners to one.

An owner also has **Everyone**, under their name in the sidebar: each person, how many requests they made today in chats and from their pages, and their pages, any of which the owner can delete.

## A member's browser

Members have the [browser tools](plugin-toolsets.md) so that the model can open a page it built, try it, and fix what is wrong before giving out the link. They also let it read sites that show nothing without JavaScript. This needs Playwright (`uv sync --extra browser`, then `playwright install chromium`); without it the tools say so and the rest works.

- **No window.** A member's browser never shows on the computer's screen, whatever the owner's `browser_headless` setting says, and never uses the owner's saved browser profile.
- **One for each chat.** Each member chat has a browser of its own, with its own cookies, closed when the chat has been idle for an hour or is deleted.
- **Public addresses only.** Everything the browser loads goes through a filter inside the server that connects to public addresses and nowhere else, so a page cannot reach this computer or the home network, by a link, a redirect or a script. The one exception is the pages this server hosts under `/p/`.

A member's browser can fill in and submit forms on public web sites, from your home's address.

## Pictures

The page shrinks a picture to at most 1600 pixels on its long side before sending it, so a phone photo is a few hundred kilobytes. The server takes JPEG and PNG.

A picture goes to the model with the message, so the model must be one that takes pictures. With oMLX the server knows which models do; for one that does not, the chat says the model cannot see pictures, and the picture is still saved.

Each picture is kept in its chat and copied to the person's `uploads` folder, so the model can put it in a page it builds.

## Pages and apps

Ask in a chat for something to open: "make me an app to practise my times tables", "turn that recipe into a page I can send to Grandma". The model writes the page into a folder of the person's files and publishes it with its `publish_page` tool. The reply shows the page as a card with **Open** and **Copy link**.

- **The link** is `/p/NAME-RANDOM/`, where the random part is 16 characters. Anyone who has the link can open the page, with no login. The link is the only thing that protects it, so it is as private as the people it was sent to keep it.
- **A page is a copy.** Changing the files changes nothing until the model publishes again; the link then stays the same.
- **Delete**, in My pages, stops the link working and deletes what the page saved. The files it was made from stay.
- A page is made of web files only (HTML, CSS, JavaScript, pictures, sound, fonts, PDF): at most 200 files and 25 MB. Other files in the folder are left out.

### What a page can do

A page adds `<script src="/p/agent.js"></script>` and then has:

```js
await agent.ask("Give me five French verbs to practise")   // the assistant's answer, as text
await agent.askJSON("... as a JSON list")                  // the same, parsed
await agent.save("scores", {robin: 9})                     // keep a value with the page
await agent.load("scores", {})                             // read it back
```

- **`agent.ask`** starts a conversation of its own for each question: it can search the web and read web pages, and nothing else. It has no files, no memory and none of the chat the page came from. `agent.ask(question, {web: false})` leaves the web out too, which is quicker. A question waits for the model like any request, and chats go first.
- **Limits on asking:** one page may ask 60 times an hour (`--page-asks N`; 0 turns asking off), and one person's pages together three times that. A question is at most 8,000 characters and is given up after four minutes.
- **`agent.save` and `agent.load`** keep up to 256 KB for the page, on the server. Everyone who opens the page reads and writes the same data: good for a shared list, and a page that wants a score for each person should ask for a name.

### Why a page cannot touch the chat

A page's script was written by the model, and the page is served from the same address as the chat. So everything under `/p/` is sent with a `sandbox` policy: the browser runs the page with an origin of its own. A page therefore has no login cookie, cannot make the chat's calls, and cannot read or write the browser's own storage, which is why `agent.save` exists. It can load pictures and sound from other sites, and can send data only to the server it came from.

## The directory

Everything is under the directory you give:

```text
DIR/users.json                 who may log in: names, roles, salted password hashes
DIR/logins.json                browsers that are logged in (hashes of their tokens)
DIR/users/NAME/files/          the person's files
DIR/users/NAME/memory.md       what the assistant remembers about them
DIR/users/NAME/files/uploads/  pictures they sent in chats
DIR/users/NAME/chats/ID/       one chat: what was shown, what the model is sent, its pictures
DIR/users/NAME/published/SLUG/ one published page: the copy that is served, and what it saved
DIR/users/NAME/usage.json      requests made, by day
```

To back up, copy the directory. To remove a person's data, delete their folder.

## Commands

```text
agent_http.py DIR adduser NAME [--owner] [--dir PATH]
agent_http.py DIR passwd NAME
agent_http.py DIR deluser NAME
agent_http.py DIR users
agent_http.py DIR [serve] [--port 8080] [--host 127.0.0.1] [--model NAME] [--parallel 1] [--page-asks 60]
```

- **Passwords** are at least 12 characters; several words in a row work well. `passwd` logs the person out everywhere. A person can also change their own password on the page.
- **`--model NAME`** is the model for every chat. Without it, the model in the agent's settings is used.
- **`--parallel N`** is how many requests the model works on at once. With the default of 1, a second person's request waits, and their page says "Waiting for the model".
- **`--page-asks N`** is how many questions one published page may ask the model in an hour.
- **`deluser`** stops the login and keeps the files. Their published pages stay up until they are deleted, from Everyone or by removing the folder.

## Reaching it from outside

The server listens on `127.0.0.1`, so only the computer itself can open the page. Two ways to open it up:

- **The home network:** `--host 0.0.0.0`, then `http://COMPUTER-NAME.local:8080/` from a phone on the same Wi-Fi. This is plain HTTP: fine at home, not for the internet.
- **Anywhere, over HTTPS:** leave the host alone and put a tunnel in front, for example [Tailscale Funnel](https://tailscale.com/docs/features/tailscale-funnel): `tailscale funnel 8080`. Nothing is installed on the phones. The page is then on the public internet, and the logins are all that protect it.

## What protects it

- Passwords are stored as salted PBKDF2 hashes. Five wrong passwords in a row lock that name, for 30 seconds at first and up to 15 minutes.
- The login cookie cannot be read by scripts, is not sent from other sites, and is marked for HTTPS only when the page is reached by a public name.
- Text from the model is put on the page as text, never as HTML, and the page loads nothing from other sites.
- Every call that changes something needs a header that a page on another site cannot send.

- A member's browser has no window and connects only to public addresses (see [A member's browser](#a-members-browser)).
- A published page runs in a sandbox, apart from the chat (see [Pages and apps](#pages-and-apps)), and what it may ask the model is limited by the hour.

What it does not do: there is no limit on how much a person may use the model in their chats, anyone who learns a page's link can use that page's allowance of questions, and for `fetch_page` a redirect check is the only defence against a web address that changes where it points after it was checked (the browser's filter connects to the address it checked, so it does not have that gap).

## Embedding

`agentlib.webapp` has the pieces: `Store` (users and chats on disk), `Pages` (published pages), `Hub` (sessions, the model queue and questions from pages) and `make_server`. `agentlib.confine.confine(session, directory, tools)` is what limits a member's session, and can be used by any program that runs sessions for people it does not fully trust.
