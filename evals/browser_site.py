"""A small local web site for browser tests and evals. Nothing leaves this machine.

Pages:

* ``/signup``  a form with text fields, a dropdown, radio buttons and a checkbox hidden behind
  a styled label. Submitting leads to ``/welcome``, which shows an account code computed from
  what was entered (:func:`account_code`), so the code can only be had by filling in the form.
* ``/shop``    a navigation bar of many links, a search box, products with script-driven
  "Add to cart" buttons, a script-built sort menu, and a checkout that asks for confirmation
  in a modal dialog. ``/order`` shows an order number computed from the cart
  (:func:`order_number`).
* ``/long``    a long page, for views that come in parts.
* ``/pay``     a card field inside an embedded frame.
"""

from __future__ import annotations

import html
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Tuple
from urllib.parse import parse_qs, urlparse

COUNTRIES = [
    "Argentina", "Australia", "Austria", "Belgium", "Brazil", "Canada", "Chile", "Denmark",
    "Egypt", "Finland", "France", "Germany", "Greece", "India", "Ireland", "Italy", "Japan",
    "Kenya", "Mexico", "Netherlands", "New Zealand", "Norway", "Peru", "Poland", "Portugal",
    "Spain", "Sweden", "Switzerland", "United Kingdom", "United States",
]  # fmt: skip

PRODUCTS: Dict[str, Tuple[str, int]] = {
    "p1": ("Brass Desk Lamp", 64),
    "p2": ("Walnut Bookend", 23),
    "p3": ("Linen Floor Lamp", 119),
    "p4": ("Ceramic Planter", 31),
    "p5": ("Wool Throw Blanket", 78),
    "p6": ("Clip-on Reading Lamp", 18),
}


def account_code(name: str, country: str, plan: str, newsletter: bool) -> str:
    n = len(name.strip()) * 7 + len(country) * 13 + {"free": 1, "pro": 2, "team": 3}.get(plan, 0) * 101
    return f"ACC-{n + (5 if newsletter else 0)}"


def order_number(items: str) -> str:
    ids = sorted(i for i in items.split(",") if i in PRODUCTS)
    total = sum(PRODUCTS[i][1] for i in ids)
    return f"ORD-{total * 3 + len(ids)}"


_STYLE = """<style>
body{font-family:sans-serif;margin:2em;max-width:60em}
.hidden-box{display:none}
.toggle{cursor:pointer;border:1px solid #888;padding:.3em .6em;border-radius:4px}
.add{cursor:pointer;display:inline-block;background:#246;color:#fff;padding:.2em .6em}
.menu{border:1px solid #888;display:inline-block;padding:.3em}
.err{color:#b00}
nav a{margin-right:.6em}
</style>"""


def _page(title: str, body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>{_STYLE}</head><body>{body}</body></html>"


def _signup() -> str:
    options = "".join(f"<option>{c}</option>" for c in COUNTRIES)
    return _page(
        "Create your account",
        f"""
<h1>Create your account</h1>
<p>All fields marked required must be filled in.</p>
<form id="f" action="/welcome" method="get" novalidate>
  <p><label for="name">Full name</label> <input id="name" name="name" required></p>
  <p><label for="email">Email</label> <input id="email" name="email" type="email" required></p>
  <p><label for="pw">Password</label> <input id="pw" name="pw" type="password" required></p>
  <p><label for="country">Country</label>
     <select id="country" name="country"><option value="">Choose…</option>{options}</select></p>
  <fieldset><legend>Plan</legend>
    <label><input type="radio" name="plan" value="free" checked> Free</label>
    <label><input type="radio" name="plan" value="pro"> Pro</label>
    <label><input type="radio" name="plan" value="team"> Team</label>
  </fieldset>
  <p><input class="hidden-box" type="checkbox" id="news" name="news" value="1">
     <label class="toggle" for="news">Send me the newsletter</label></p>
  <p id="err" class="err"></p>
  <button type="submit">Create account</button>
</form>
<script>
document.getElementById('f').addEventListener('submit', (e) => {{
  const v = (id) => document.getElementById(id).value.trim();
  let msg = '';
  if (!v('name')) msg = 'Please enter your full name.';
  else if (!/^[^@\\s]+@[^@\\s]+\\.[a-z]+$/i.test(v('email'))) msg = 'Please enter a valid email address.';
  else if (v('pw').length < 6) msg = 'The password must have at least 6 characters.';
  else if (!v('country')) msg = 'Please choose a country.';
  document.getElementById('err').textContent = msg;
  if (msg) e.preventDefault();
}});
</script>""",
    )


def _welcome(q: Dict[str, list]) -> str:
    get = lambda k: (q.get(k) or [""])[0]  # noqa: E731
    name, country, plan = get("name"), get("country"), get("plan")
    news = get("news") == "1"
    code = account_code(name, country, plan, news)
    return _page(
        "Welcome",
        f"<h1>Welcome, {html.escape(name)}!</h1>"
        f"<p>Your account is ready. Plan: {html.escape(plan.title())}. Country: {html.escape(country)}. "
        f"Newsletter: {'yes' if news else 'no'}.</p>"
        f"<p>Your account code is <b>{code}</b>.</p><p><a href='/shop'>Go to the shop</a></p>",
    )


def _shop(q: Dict[str, list]) -> str:
    term = (q.get("q") or [""])[0].strip().lower()
    nav = "".join(f"<a href='/long?topic={i}'>Department {i}</a> " for i in range(1, 31))
    rows = []
    for pid, (name, price) in PRODUCTS.items():
        if term and term not in name.lower():
            continue
        rows.append(
            f"<li><b>{name}</b> ${price} "
            f"<span class='add' data-id='{pid}' onclick='add(this)'>Add to cart</span></li>"
        )
    found = "".join(rows) or "<li>No products match.</li>"
    return _page(
        "Corner Shop",
        f"""
<nav>{nav}</nav>
<h1>Corner Shop</h1>
<form action="/shop" method="get">
  <input name="q" type="search" placeholder="Search products" value="{html.escape(term)}">
  <button type="submit">Search</button>
</form>
<p>Sort by: <span id="sort" class="menu" role="combobox" aria-expanded="false" tabindex="0"
   onclick="openSort()">Featured</span></p>
<div id="sortlist"></div>
<h2>Products</h2>
<ul id="list">{found}</ul>
<p>Cart: <span id="count">0 items</span></p>
<button id="checkout" disabled onclick="document.getElementById('confirm').showModal()">Check out</button>
<dialog id="confirm">
  <p>Place this order?</p>
  <button onclick="location.href='/order?items=' + cart.join(',')">Place order</button>
  <button onclick="document.getElementById('confirm').close()">Cancel</button>
</dialog>
<script>
const cart = [];
function add(el) {{
  cart.push(el.dataset.id);
  el.textContent = 'Added';
  document.getElementById('count').textContent = cart.length + (cart.length === 1 ? ' item' : ' items');
  document.getElementById('checkout').disabled = false;
}}
function openSort() {{
  const box = document.getElementById('sortlist');
  document.getElementById('sort').setAttribute('aria-expanded', 'true');
  box.innerHTML = '';
  for (const name of ['Featured', 'Price: low to high', 'Price: high to low']) {{
    const o = document.createElement('div');
    o.setAttribute('role', 'option');
    o.textContent = name;
    o.onclick = () => {{
      document.getElementById('sort').textContent = name;
      document.getElementById('sort').setAttribute('aria-expanded', 'false');
      box.innerHTML = '';
      const ul = document.getElementById('list');
      const lis = Array.from(ul.children);
      const price = (li) => Number((li.textContent.match(/\\$(\\d+)/) || [0, 0])[1]);
      if (name !== 'Featured') lis.sort((a, b) => name.includes('low to') ? price(a) - price(b) : price(b) - price(a));
      lis.forEach((li) => ul.appendChild(li));
    }};
    box.appendChild(o);
  }}
}}
</script>""",
    )


def _order(q: Dict[str, list]) -> str:
    items = (q.get("items") or [""])[0]
    names = ", ".join(PRODUCTS[i][0] for i in items.split(",") if i in PRODUCTS) or "nothing"
    return _page(
        "Order placed",
        f"<h1>Thank you!</h1><p>You ordered: {names}.</p>"
        f"<p>Your order number is <b>{order_number(items)}</b>.</p>",
    )


def _long(q: Dict[str, list]) -> str:
    topic = (q.get("topic") or ["1"])[0]
    paras = "".join(
        f"<h2>Section {i}</h2><p>Paragraph {i} of department {html.escape(topic)}. "
        + "This sentence is filler so that the page is long. " * 6
        + f"</p><p><a href='/long?topic={i}'>More about section {i}</a></p>"
        for i in range(1, 41)
    )
    return _page("A long page", f"<h1>Department {html.escape(topic)}</h1>{paras}<p>The last line says: marmalade.</p>")


def _pay() -> str:
    return _page(
        "Payment",
        "<h1>Payment</h1><p>Enter your card below.</p>"
        "<iframe src='/cardframe' width='400' height='120' title='Card'></iframe>",
    )


def _cardframe() -> str:
    return _page(
        "Card",
        "<label for='card'>Card number</label> <input id='card' name='card'>"
        "<button onclick=\"document.getElementById('ok').textContent='Card saved: ' + "
        "document.getElementById('card').value.slice(-4)\">Save card</button><p id='ok'></p>",
    )


def render(path: str) -> Tuple[int, str]:
    """``(status, html)`` for a request path with its query string."""
    u = urlparse(path)
    q = parse_qs(u.query)
    route = u.path.rstrip("/") or "/"
    if route == "/signup":
        return 200, _signup()
    if route == "/welcome":
        return 200, _welcome(q)
    if route in ("/shop", "/"):
        return 200, _shop(q)
    if route == "/order":
        return 200, _order(q)
    if route == "/long":
        return 200, _long(q)
    if route == "/pay":
        return 200, _pay()
    if route == "/cardframe":
        return 200, _cardframe()
    return 404, _page("Not found", "<h1>Not found</h1>")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        status, body = render(self.path)
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:  # quiet
        pass


def start() -> Tuple[ThreadingHTTPServer, str]:
    """Serve the site on a free local port. Returns ``(server, base_url)``."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, name="browser-site", daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
