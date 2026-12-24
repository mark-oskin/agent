#!/usr/bin/env python3
"""
A chat page for several people, served from this computer: each with their own login,
chats, files and memory.

    agent_http.py DIR adduser NAME [--owner] [--dir PATH]    add a person (asks for a password)
    agent_http.py DIR passwd NAME                            give them a new password
    agent_http.py DIR deluser NAME                           stop them logging in (files are kept)
    agent_http.py DIR users                                  who can log in
    agent_http.py DIR [serve] [--port 8080] [--host 127.0.0.1] [--model NAME] [--page-asks 60]

DIR holds everything: who may log in, and each person's chats, files, memory and published pages.

An owner's chats are the full agent: every tool, slash commands, any directory. Everyone else
is a member: their chats can search and read the web and work with files in their own folder
under DIR, and nothing else on this computer. Members cannot run commands or change settings;
the model is the one this program was started with.

The server listens on this computer only unless --host says otherwise. To reach it from
elsewhere, put something in front of it that provides HTTPS, such as ``tailscale funnel 8080``.

See docs/http.md.
"""

from __future__ import annotations

import _bootstrap

_bootstrap.ensure_runtime(__file__)

import argparse
import getpass
import sys
from typing import Optional


def _ask_password(name: str) -> str:
    from agentlib.webapp.store import MIN_PASSWORD

    while True:
        a = getpass.getpass(f"Password for {name} ({MIN_PASSWORD} characters or more): ")
        if len(a) < MIN_PASSWORD:
            print(f"That is {len(a)} characters; it must be at least {MIN_PASSWORD}.")
            continue
        if a == getpass.getpass("Again: "):
            return a
        print("Those were not the same.")


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="A chat page for several people, served from this computer.")
    p.add_argument("root", metavar="DIR", help="where users, chats, files and memory are kept")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="run the server (the default)")
    for q in (p, s):
        q.add_argument("--port", type=int, default=None, help="port to listen on (default 8080)")
        q.add_argument("--host", default=None, help="address to listen on (default 127.0.0.1: this computer only)")
        q.add_argument("--model", default=None, help="model every chat uses (default: the one in the agent's settings)")
        q.add_argument("--parallel", type=int, default=None, help="requests the model works on at once (default 1)")
        q.add_argument(
            "--page-asks",
            type=int,
            default=None,
            help="questions one published page may ask the model in an hour (default 60; 0: none)",
        )
    a = sub.add_parser("adduser", help="add a person")
    a.add_argument("name")
    a.add_argument("--owner", action="store_true", help="the full agent, not confined to a folder")
    a.add_argument("--dir", default=None, help="where an owner's chats start (default: their folder under DIR)")
    w = sub.add_parser("passwd", help="give a person a new password")
    w.add_argument("name")
    d = sub.add_parser("deluser", help="stop a person logging in (their files are kept)")
    d.add_argument("name")
    sub.add_parser("users", help="list who can log in")
    args = p.parse_args(argv)

    from agentlib.webapp.store import MEMBER, OWNER, Store, StoreError

    store = Store(args.root)
    try:
        if args.cmd == "adduser":
            name = Store.check_name(args.name)
            if store.user(name):
                print(f"{name} exists already. Use passwd to change the password.")
                return 1
            if args.dir and not args.owner:
                print("--dir is for an owner; a member's files are always in their folder under DIR.")
                return 1
            store.set_user(name, _ask_password(name), role=OWNER if args.owner else MEMBER, directory=args.dir)
            print(f"Added {name} ({'owner' if args.owner else 'member'}). Their files: {store.files_dir(name)}")
            return 0
        if args.cmd == "passwd":
            name = Store.check_name(args.name)
            if not store.user(name):
                print(f"There is no user {name!r}.")
                return 1
            store.set_user(name, _ask_password(name))
            print(f"Password changed. {name} is logged out everywhere.")
            return 0
        if args.cmd == "deluser":
            store.remove_user(Store.check_name(args.name))
            print(f"{args.name} can no longer log in. Their files are still in {store.user_dir(args.name)}")
            return 0
        if args.cmd == "users":
            users = store.users()
            if not users:
                print("Nobody yet. Add someone with: adduser NAME")
            for name in sorted(users):
                print(f"{name:<20} {users[name].get('role', MEMBER):<7} {store.files_dir(name)}")
            return 0
    except StoreError as e:
        print(e)
        return 1

    from agentlib.webapp.chats import Hub
    from agentlib.webapp.server import make_server

    if not store.users():
        print(f"Nobody can log in yet. Add yourself first:\n  {sys.argv[0]} {args.root} adduser NAME --owner")
        return 1
    host = args.host or "127.0.0.1"
    port = args.port or 8080
    hub = Hub(store, model=args.model or "", parallel=args.parallel or 1, page_asks_per_hour=args.page_asks)
    try:
        server, _handler = make_server(store, hub, host, port)
    except OSError as e:
        print(f"Cannot listen on {host}:{port}: {e}")
        return 1
    hub.start_upkeep()
    where = "this computer only" if host in ("127.0.0.1", "localhost", "::1") else "anyone who can reach this address"
    print(f"agent_http: http://{host}:{port}/  ({where})", flush=True)
    print(f"Data: {store.root}   Users: {', '.join(sorted(store.users()))}", flush=True)
    if args.model:
        print(f"Model: {args.model}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        hub.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
