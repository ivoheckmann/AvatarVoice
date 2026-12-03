"""
Tests that the logs carry no conversation text, only times and lengths
(no GPU or models needed):

    python -u voicechat/tests/test_log_no_text.py
"""
from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import logging
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "avatarforcing"))

MARKER = "xylophone"
TEXT_NAMES = {"text", "phrase", "phrase_tts", "user_text"}


@contextmanager
def captured_logs():
    """Collects every log line from INFO up, like the server's file handler."""
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


def check(lines, n_lengths=1):
    """No marker anywhere, and the lines we expect are there (an empty capture must not pass)."""
    assert not [l for l in lines if MARKER in l.lower()], [l for l in lines if MARKER in l.lower()]
    assert sum("chars=" in l for l in lines) >= n_lengths, lines


# ---------- static: every log call in voicechat/ ----------
def _logged_text_names(call: ast.Call) -> set[str]:
    """Text variables a log call formats, other than inside len(...)."""
    found = set()

    def walk(node):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "len":
            return
        if isinstance(node, ast.Name) and node.id in TEXT_NAMES:
            found.add(node.id)
        for child in ast.iter_child_nodes(node):
            walk(child)

    for arg in call.args:
        walk(arg)
    return found


def test_no_log_call_formats_conversation_text():
    hits = []
    for path in sorted((ROOT / "voicechat").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and getattr(node.func.value, "id", None) == "log"):
                names = _logged_text_names(node)
                if names:
                    hits.append(f"{path.name}:{node.lineno} {sorted(names)}")
    assert not hits, hits


# ---------- runtime ----------
class FakeLLM:
    def __init__(self, fragments):
        self.fragments = fragments

    async def stream(self, user_text):
        for f in self.fragments:
            yield f


class FakeTTS:
    async def stream(self, text):
        yield np.ones(2400, np.float32)


class FakeWorker:
    def submit_tts(self, phrase, pcm_16k):
        fut = concurrent.futures.Future()
        fut.set_result(1.0)
        return fut


def test_reply_pipeline_logs_lengths_only():
    from voicechat.reply_pipeline import reply_pipeline

    async def run():
        # "..." has nothing speakable and is skipped
        llm = FakeLLM([f"The {MARKER} is loud. ", "... ", f"A second {MARKER}."])
        await asyncio.wait_for(reply_pipeline(
            f"tell me about the {MARKER}", llm, FakeTTS(), None, None, None, lambda: 0.0,
            worker=FakeWorker()), 2.0)

    with captured_logs() as lines:
        asyncio.run(run())
    check(lines, n_lengths=4)   # the user's turn, two phrases, one skipped


def test_non_speakable_phrase_logs_length_only():
    from voicechat.reply_pipeline import speak_phrase

    with captured_logs() as lines:
        fut = asyncio.run(speak_phrase("...", FakeTTS(), None, None, None, lambda: 0.0, worker=FakeWorker()))
    assert fut is None
    assert any("non-speakable" in l and "chars=3" in l for l in lines), lines


def test_llm_stream_logs_length_only():
    import httpx
    from voicechat.llm import VLLMClient

    reply = f"The {MARKER} is loud."
    body = "".join(f'data: {{"choices": [{{"delta": {{"content": "{w} "}}}}]}}\n\n' for w in reply.split())
    body += "data: [DONE]\n\n"

    async def run():
        llm = VLLMClient("m")
        await llm._client.aclose()
        llm._client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text=body)))
        got = "".join([f async for f in llm.stream(f"what is a {MARKER}?")])
        await llm.close()
        return got

    with captured_logs() as lines:
        got = asyncio.run(run())
    assert MARKER in got
    check(lines)
    assert any("TTFT=" in l and f"chars={len(reply)}" in l for l in lines), lines


def test_tts_stream_logs_length_only():
    from voicechat.tts import PhononTTS

    tts = PhononTTS.__new__(PhononTTS)
    tts.sample_rate = 24000
    tts._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    tts._blocking_stream = lambda text: iter([np.ones(2400, np.float32)])
    text = f"The {MARKER} is loud."

    async def run():
        return [c async for c in tts.stream(text)]

    with captured_logs() as lines:
        assert len(asyncio.run(run())) == 1
    check(lines)
    assert any("TTFA=" in l and f"chars={len(text)}" in l for l in lines), lines


class FakeRing:
    write_ts = 0.0

    def write(self, data, start_ts):
        pass


def test_worker_schedule_logs_length_only():
    from voicechat.avatar_worker import AvatarWorker

    w = AvatarWorker.__new__(AvatarWorker)
    w._sched_lock = threading.Lock()
    w._tts_epoch = 1
    w.af_ring, w.pcm_ring = FakeRing(), FakeRing()
    w.playhead = lambda: 2.0
    phrase = f"The {MARKER} is loud."
    pcm = np.zeros(16000, np.float32)

    with captured_logs() as lines:
        w._schedule_phrase(1, phrase, np.zeros((25, 4), np.float32), pcm, 18.0, "wav2vec")
        w._schedule_phrase(0, phrase, np.zeros((25, 4), np.float32), pcm, 18.0, "wav2vec")   # stale epoch
    check(lines, n_lengths=2)
    assert any("scheduled@2.00" in l and "audio=1.00s" in l for l in lines), lines
    assert any("dropped (barge-in)" in l for l in lines), lines


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:300]}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed", flush=True)
    sys.exit(1 if failed else 0)
