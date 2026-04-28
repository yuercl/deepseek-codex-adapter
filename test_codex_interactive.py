#!/usr/bin/env python3
"""Test Codex in interactive mode via PTY to verify CPA integration."""

import os
import pty
import select
import time
import sys
import signal


def test_codex():
    pid, fd = pty.fork()
    if pid == 0:
        # Child — run Codex with CPA profile
        os.execvp("codex", ["codex", "--profile", "cpa"])
        return

    # Parent — interact with Codex via PTY
    output = b""
    try:
        # Helper to read available data
        def read_output(timeout=2):
            data = b""
            deadline = time.time() + timeout
            while time.time() < deadline:
                r, _, _ = select.select([fd], [], [], 0.5)
                if r:
                    try:
                        chunk = os.read(fd, 4096)
                        if chunk:
                            data += chunk
                        else:
                            break
                    except OSError:
                        break
            return data

        # Wait for Codex to start (first prompt)
        time.sleep(5)
        initial = read_output(3)

        # Check if we see the prompt, then send a command
        os.write(fd, b"echo hello\n")
        time.sleep(8)
        response = read_output(5)

        # Exit
        os.write(fd, b"exit\n")
        time.sleep(2)
        final = read_output(2)

        output = initial + response + final

    finally:
        os.close(fd)
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        os.waitpid(pid, 0)

    return output


if __name__ == "__main__":
    print("Starting Codex interactive test...")
    result = test_codex()
    text = result.decode("utf-8", errors="replace")

    # Strip ANSI escape codes for readability
    import re
    clean = re.sub(r'\x1b\[[0-9;]*[a-zA-Z]', '', text)
    clean = re.sub(r'\x1b\][0-9;]*[^\x1b]*(\x1b\\)?', '', clean)

    print("=== RAW LENGTH:", len(text), "===")
    print("=== CLEANED OUTPUT ===")
    print(clean[:2000])
