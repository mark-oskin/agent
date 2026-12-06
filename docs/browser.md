---
title: Browser tools
description: Let the model drive web pages, filling in forms, clicking buttons, choosing from dropdowns and logging in.
---

# Browser tools

The `browser` toolset lets the model use a real web browser: open a page, type into fields, click buttons and links, choose from dropdowns, tick checkboxes, and read what happens. Use it for pages that need interaction. To only read an article, `fetch_page` is faster.

```text
/tools enable browser
```

It needs Playwright and a browser to drive, installed once:

```bash
uv sync --extra browser
uv run playwright install chromium webkit
```

Then ask in plain words:

```text
Open example.com/signup and create an account for Maria Santos, maria@example.org, Portugal, the Pro plan.
```

---

## How the model sees a page

A page is shown to the model as text, in reading order. Everything that can be acted on has a number:

```text
Page: Create your account
URL: https://example.com/signup

# Create your account
[1] text field "Full name" (empty, required)
[2] email field "Email" (empty, required)
[3] password field "Password" (empty, required)
[4] dropdown "Country" = "Choose…"; options: Choose…, Argentina, Australia, Austria (+27 more)
Plan
[5] radio "Free" (selected)
[6] radio "Pro"
[8] checkbox "Send me the newsletter" (not checked)
[9] button "Create account"
```

The model acts by number, for example `browser_fill` with element 2. It never writes a CSS selector and never looks at a picture, so this works with models that have no vision.

After each action the tool says what changed, so the model rarely has to look again:

```text
Clicked [9] button "Create account".
New on the page:
Please enter a valid email address.
```

If the action led to another page, the new page is shown instead. If it opened a dialog, only the dialog is shown, because nothing else can be used until it is dealt with.

### Kept small for small models

- A long page comes in parts of about 6,000 characters; `browser_view` with `part` shows the next one.
- A long run of links (a navigation bar) is cut to the first five, with a count of the rest.
- `browser_view` with `find` shows only the lines containing a word, with the button or text next to each match.
- A number is never used twice in a browser session. A number from an earlier page cannot hit the wrong element; the tool answers that it is gone and shows the page as it is.

---

## The tools

| Tool | What it does |
|---|---|
| `browser_open` | Open a URL and show the page. |
| `browser_click` | Click a link, button, checkbox, radio button, tab or menu option. |
| `browser_fill` | Type into a field or text area, replacing what is there. `submit` presses Enter afterwards. |
| `browser_select` | Choose an option in a dropdown. The option may be given loosely (`portugal`); if nothing matches, the options are listed. |
| `browser_view` | Show the page again: another `part`, the lines matching `find`, or after waiting for some text (`wait_for`). |
| `browser_read` | The page's full text, without numbers; `find` shows the parts about some words. |
| `browser_press` | Press a key (Enter, Escape, Tab, ArrowDown), on an element or on the page. |
| `browser_back` | Go back one page. |
| `browser_close` | Close the browser. |

An element can also be named by its label (`"Create account"`) when that is unambiguous.

What it handles: text, email, password, number and date fields; text areas; dropdowns; radio buttons and checkboxes, including ones hidden behind a styled label; buttons made from other elements by script; menus built by script (clicking one shows its options as new elements); modal dialogs; forms inside embedded frames; links that open a new tab; and the page's own alert and confirm boxes, which are accepted and reported.

What it does not do: upload files, drag and drop, solve CAPTCHAs, or look at images.

---

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `browser_engine` | `chromium` | `chromium`, or `webkit` (the engine Safari uses; it is not Safari itself). |
| `browser_headless` | on | Run without a window. `/set browser_headless off` shows the window, so you can watch, or log in by hand. |
| `browser_executable` | (empty) | Path to a Chromium-family browser to drive in place of Playwright's own. |
| `browser_profile_dir` | (empty) | A directory that keeps cookies and logins between runs. Empty starts clean every time. |

A change takes effect the next time a page is opened.

### Brave

```text
/set browser_executable "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"
/set browser_profile_dir ~/.agent-browser
/save
```

This drives Brave with a profile of its own. It is not your everyday Brave profile: Chromium browsers refuse automation on the default profile. To use a site that needs a login, turn `browser_headless` off, let the model open the site, log in yourself in the window, and the profile directory keeps you logged in for later runs.

### Safari

Safari itself cannot be driven by these tools. `/set browser_engine webkit` uses the same engine, which is enough to check how a page behaves in Safari, but it does not have your Safari tabs or logins.

---

## Notes

- Only `http://` and `https://` addresses are opened.
- One browser is shared by every session in the process, so two lanes of `agent_tui` see the same page.
- A web page is untrusted text. The model reads it like any tool result, and a page can contain instructions aimed at the model; review what it does on sites you do not control, especially with a saved login.
- The evals include browser cases against a local test site: `uv run python -m evals --tag browser`.

## See also

- [Plugin toolsets](plugin-toolsets.md)
- [Core tools](core-tools.md) (`fetch_page`, `search_web`)
- [Settings (`/set`, `/show`)](settings-repl.md)
