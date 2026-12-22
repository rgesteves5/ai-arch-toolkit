"""Loopback server that speaks enough of OpenAI's Chat Completions for both libraries.

It answers from a script and counts every request it receives, so a test compares what each
library *says* it spent with what the server actually served.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

type Script = Callable[[int, dict[str, Any]], tuple[int, dict[str, Any]]]


@dataclass(slots=True)
class Served:
    """What the server did."""

    url: str = ""
    requests: int = 0
    completed: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def reply(
    model: str, *, tool: str | None = None, prompt_tokens: int = 0, output_tokens: int = 0
) -> tuple[int, dict[str, Any]]:
    """A 200: a call to ``tool`` when given, otherwise a final answer."""
    message: dict[str, Any] = {"role": "assistant", "content": None if tool else "feito"}
    if tool:
        call = {"name": tool, "arguments": json.dumps({"city": "Lisboa"})}
        message["tool_calls"] = [
            {"id": f"call_{time.monotonic_ns()}", "type": "function", "function": call}
        ]
    return 200, {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool else "stop",
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
        },
    }


@contextmanager
def fake_openai(script: Script, *, delay: float = 0.0) -> Iterator[Served]:
    """Serve ``script(n, body)`` for the ``n``-th request (from 1) until the block ends."""
    served = Served()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with served.lock:
                served.requests += 1
                n = served.requests
            time.sleep(delay)
            status, payload = script(n, body)
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            if status == 200:
                with served.lock:
                    served.completed += 1

        def log_message(self, *_: object) -> None: ...

    class Server(ThreadingHTTPServer):
        request_queue_size = 64
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)
    served.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield served
    finally:
        server.shutdown()
        server.server_close()
