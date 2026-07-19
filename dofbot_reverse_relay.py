#!/usr/bin/env python3
"""Pair a VM reverse connection with a localhost SSH client."""

import argparse
import hmac
import socket
import threading


def receive_line(connection, limit=256):
    data = bytearray()
    while len(data) < limit:
        chunk = connection.recv(1)
        if not chunk:
            break
        if chunk == b"\n":
            return bytes(data)
        data.extend(chunk)
    raise ConnectionError("invalid tunnel handshake")


def pump(source, destination):
    try:
        while True:
            data = source.recv(65536)
            if not data:
                break
            destination.sendall(data)
    except OSError:
        pass
    finally:
        try:
            destination.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def bridge(first, second):
    worker = threading.Thread(target=pump, args=(first, second), daemon=True)
    worker.start()
    pump(second, first)
    worker.join()


def make_listener(address, port):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((address, port))
    listener.listen(2)
    return listener


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token", required=True)
    parser.add_argument("--listen-address", default="0.0.0.0")
    parser.add_argument("--public-port", type=int, default=49022)
    parser.add_argument("--local-port", type=int, default=49222)
    parser.add_argument("--allowed-source")
    args = parser.parse_args()

    public_listener = make_listener(args.listen_address, args.public_port)
    local_listener = make_listener("127.0.0.1", args.local_port)
    print(
        f"relay ready: {args.listen_address}:{args.public_port} -> "
        f"127.0.0.1:{args.local_port}",
        flush=True,
    )

    while True:
        remote, remote_address = public_listener.accept()
        try:
            if args.allowed_source and remote_address[0] != args.allowed_source:
                raise PermissionError(f"source {remote_address[0]} is not allowed")
            remote.settimeout(5.0)
            supplied_token = receive_line(remote).decode("ascii")
            if not hmac.compare_digest(supplied_token, args.token):
                raise PermissionError("incorrect tunnel token")
            remote.sendall(b"OK\n")
            remote.settimeout(None)
            print(f"VM connected from {remote_address[0]}", flush=True)

            local, _ = local_listener.accept()
            print("local SSH client connected", flush=True)
            try:
                bridge(remote, local)
            finally:
                local.close()
            print("SSH session closed; waiting for VM", flush=True)
        except Exception as error:
            print(f"rejected connection: {error}", flush=True)
        finally:
            remote.close()


if __name__ == "__main__":
    main()
