"""`kerf-gen key add` makes an API key; `kerf-gen serve` serves Posterior v2, under `/v2`, with
its reference render model."""
import argparse
import os
import sys

from . import keys, server


def main(argv):
    parser = argparse.ArgumentParser(
        prog="kerf-gen",
        description="Kerf's reference render server: Posterior v2, with its reference render model.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    key = commands.add_parser("key", help="the API keys the server takes")
    key_commands = key.add_subparsers(dest="key_command", required=True)
    add = key_commands.add_parser("add", help="make a key and print it, once")
    add.add_argument("--data", required=True, help="the server's data folder")
    add.add_argument("--name", default="key", help="what the key is for, to tell it from others")

    serve = commands.add_parser("serve", help="serve the API")
    serve.add_argument("--data", required=True, help="the server's data folder: its keys and files")
    serve.add_argument(
        "--listen", default="127.0.0.1:8190", help="host:port to listen at; port 0 is any free one"
    )

    said = parser.parse_args(argv)
    if said.command == "key":
        print(keys.add(said.data, said.name))
        return 0

    if not len(keys.Keys(said.data)):
        print(
            f"{said.data} has no API key yet: `kerf-gen key add --data {said.data}` makes one",
            file=sys.stderr,
        )
        return 2
    os.makedirs(said.data, exist_ok=True)
    httpd = server.make_server(said.data, said.listen)
    host, port = httpd.server_address[:2]
    # The first line says where it listens, which a program that started it reads.
    print(f"listening on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0
