#!/usr/bin/env python3
"""Expose the VM's local SSH port through the Mac relay."""

import argparse
import socket
import threading
import time


def receive_line(connection, limit=256):
    data = bytearray()
    while len(data) < limit:
        chunk = connection.recv(1)
        if not chunk:
            break
        if chunk == b"\n":
            return bytes(data)
        data.extend(chunk)
    raise ConnectionError("invalid relay response")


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


def run_once(host, port, token):
    relay = socket.create_connection((host, port), timeout=10.0)
    try:
        relay.settimeout(5.0)
        relay.sendall(token.encode("ascii") + b"\n")
        if receive_line(relay) != b"OK":
            raise PermissionError("relay rejected the connection")
        relay.settimeout(None)

        local_ssh = socket.create_connection(("127.0.0.1", 22), timeout=5.0)
        try:
            local_ssh.settimeout(None)
            print("Tunnel connected; keep this terminal open.", flush=True)
            bridge(relay, local_ssh)
        finally:
            local_ssh.close()
    finally:
        relay.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=49022)
    parser.add_argument("--token", required=True)
    args = parser.parse_args()

    while True:
        try:
            run_once(args.host, args.port, args.token)
            print("SSH session ended; reconnecting...", flush=True)
        except KeyboardInterrupt:
            break
        except Exception as error:
            print(f"Tunnel unavailable: {error}; retrying...", flush=True)
        time.sleep(2.0)


if __name__ == "__main__":
    main()
