"""
Accounts from the command line -- for when sign-up on the web page is closed
(RAG_REGISTRATION_CLOSED=1). Uses the same database as server.py (RAG_DB_PATH,
default data/app.db).

    python manage_users.py list
    python manage_users.py add <username> [--password PW]     # no --password: a random one is printed
    python manage_users.py passwd <username> [--password PW]  # also logs that user out everywhere
    python manage_users.py admin <username> [--off]           # the research report at /admin
"""
import argparse
import secrets
import sys

import db


def new_password(given):
    return given if given else secrets.token_urlsafe(9)  # 12 characters


def main(argv=None):
    parser = argparse.ArgumentParser(description="Manage webapp accounts")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list accounts")
    for name, text in (("add", "create an account"), ("passwd", "set a new password")):
        p = sub.add_parser(name, help=text)
        p.add_argument("username")
        p.add_argument("--password", help="default: generate a random one")
    p = sub.add_parser("admin", help="let an account open the research report (/admin)")
    p.add_argument("username")
    p.add_argument("--off", action="store_true", help="take the admin right away instead")
    args = parser.parse_args(argv)

    store = db.Store()
    if args.cmd == "list":
        admins = set(store.list_admins())
        for u in store.list_users():
            print(f"{u['id']:>4}  {u['username']}" + ("  (admin)" if u["username"] in admins else ""))
        return 0
    if args.cmd == "admin":
        if not store.set_admin(args.username, not args.off):
            print(f"no such user: {args.username}", file=sys.stderr)
            return 1
        print(f"admin {'off' if args.off else 'on'}: {args.username}")
        return 0
    password = new_password(args.password)
    try:
        if args.cmd == "add":
            store.create_user(args.username, password)
        elif not store.set_password(args.username, password):
            print(f"no such user: {args.username}", file=sys.stderr)
            return 1
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"{args.cmd}: {args.username}  password: {password}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Thai messages on a cp874 Windows console
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
