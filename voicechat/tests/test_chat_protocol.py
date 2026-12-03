"""
Tests for the data-channel messages added in the fork (no GPU or models needed):

  {type: "state", value}        idle / listening / thinking / speaking
  {type: "error", code, text}   stt / llm / tts / no_speech, always followed by state idle
  {who: "avatar", text, delayMs}

Run with the server stopped (importing voicechat.server reopens logs/server.log):

    python -u voicechat/tests/test_chat_protocol.py
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import threading
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "avatarforcing"))

from voicechat.turn_state import TurnState


# ---------- fakes ----------
class Clock:
    """Playback cursor and end of scheduled audio, set by hand."""
    def __init__(self):
        self.cursor = 0.0
        self.audio_end = 0.0


def make_state():
    sent, clock = [], Clock()
    return TurnState(sent.append, lambda: clock.cursor, lambda: clock.audio_end), sent, clock


def states(sent):
    return [m["value"] if m.get("type") == "state" else m.get("code") or m.get("who") for m in sent]


class FakeLLM:
    """Yields the fragments, then raises `error` (if any) or hangs (`hang`)."""
    def __init__(self, fragments=(), error=None, hang=False):
        self.fragments, self.error, self.hang = fragments, error, hang

    async def stream(self, user_text):
        for f in self.fragments:
            yield f
        if self.hang:
            await asyncio.sleep(3600)
        if self.error:
            raise self.error


class FakeTTS:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on

    async def stream(self, text):
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("tts broke")
        yield np.ones(2400, np.float32)


class FakeWorker:
    """Collects submitted phrases; the test resolves their futures."""
    def __init__(self):
        self.submitted = []

    def submit_tts(self, phrase, pcm_16k):
        fut = concurrent.futures.Future()
        self.submitted.append((phrase, fut))
        return fut


def run_pipeline(llm, tts, worker, on_phrase=None, **kw):
    from voicechat.reply_pipeline import reply_pipeline
    return reply_pipeline("hi", llm, tts, None, None, None, lambda: 0.0,
                          worker=worker, on_phrase=on_phrase, **kw)


async def wait_for_phrases(worker, n):
    while len(worker.submitted) < n:
        await asyncio.sleep(0.005)


class FakeChannel:
    readyState = "open"

    def __init__(self):
        self.sent = []

    def send(self, data):
        self.sent.append(json.loads(data))


def make_session():
    from voicechat import server
    sess = server.Session("t")
    sess.chat_ch = FakeChannel()
    return server, sess, sess.chat_ch.sent


# ---------- TurnState ----------
def test_state_idle_when_channel_opens():
    turn, sent, _ = make_state()
    turn.open()
    assert sent == [{"type": "state", "value": "idle"}]


def test_state_follows_a_turn():
    turn, sent, clock = make_state()
    turn.open()
    turn.speech_started()
    turn.turn_started()
    clock.cursor = 1.0
    clock.audio_end = 3.5                 # phrase scheduled for 1.5 .. 3.5
    turn.phrase_scheduled(1.5)
    turn.update()
    assert states(sent) == ["idle", "listening", "thinking"], "speaking before the audio is reached"
    clock.cursor = 1.5
    turn.update()
    turn.turn_finished()                  # reply fully scheduled, still playing
    clock.cursor = 3.4
    turn.update()
    assert states(sent) == ["idle", "listening", "thinking", "speaking"]
    clock.cursor = 3.5
    turn.update()
    turn.update()
    assert states(sent) == ["idle", "listening", "thinking", "speaking", "idle"]


def test_state_stays_speaking_between_phrases():
    turn, sent, clock = make_state()
    turn.turn_started()
    clock.audio_end = 1.0
    turn.phrase_scheduled(0.5)
    clock.cursor = 0.6
    turn.update()
    clock.cursor = 1.2                    # first phrase played, LLM still working
    turn.update()
    clock.audio_end = 2.5
    turn.phrase_scheduled(1.5)            # next phrase lies ahead of the cursor
    turn.update()
    assert states(sent) == ["thinking", "speaking"]
    turn.turn_finished()
    clock.cursor = 2.5
    turn.update()
    assert states(sent) == ["thinking", "speaking", "idle"]


def test_state_stays_speaking_when_cursor_steps_back():
    turn, sent, clock = make_state()
    turn.turn_started()
    clock.audio_end = 2.0
    turn.phrase_scheduled(0.5)
    clock.cursor = 0.5
    turn.update()
    clock.cursor = 0.4                    # playback delay grew
    turn.update()
    assert states(sent) == ["thinking", "speaking"]


def test_state_thinking_again_after_an_earlier_reply():
    turn, sent, clock = make_state()
    turn.turn_started()
    clock.audio_end = 1.0
    turn.phrase_scheduled(0.5)
    turn.turn_finished()
    clock.cursor = 2.0
    turn.update()                         # idle
    turn.speech_started()
    turn.turn_started()
    assert states(sent)[-2:] == ["listening", "thinking"]


def test_error_waits_for_scheduled_audio():
    turn, sent, clock = make_state()
    turn.turn_started()
    clock.audio_end = 2.0
    turn.phrase_scheduled(0.5)
    clock.cursor = 1.0
    turn.turn_finished("llm")             # failed mid-reply, 1 s of audio still to play
    turn.update()
    assert states(sent) == ["thinking", "speaking"], "error sent before the scheduled audio played"
    clock.cursor = 2.0
    turn.update()
    assert sent[-2] == {"type": "error", "code": "llm", "text": "Sprachmodell antwortet nicht"}
    assert sent[-1] == {"type": "state", "value": "idle"}


def test_error_is_followed_by_idle_even_while_listening():
    turn, sent, _ = make_state()
    turn.turn_started()
    turn.speech_started()                 # next turn starts while STT still runs
    turn.turn_finished("stt")
    assert states(sent) == ["thinking", "listening", "stt", "idle", "listening"]


# ---------- reply_pipeline ----------
def test_pipeline_reports_schedule_time():
    async def run():
        worker, got = FakeWorker(), []
        task = asyncio.create_task(run_pipeline(
            FakeLLM(["One. ", "Two."]), FakeTTS(), worker, lambda p, ts: got.append((p, ts))))
        await wait_for_phrases(worker, 2)
        assert not got, "phrase reported before the worker scheduled it"
        # resolved on another thread, like the avatar worker does
        t = threading.Thread(target=lambda: [f.set_result(1.0 + i) for i, (_, f) in enumerate(worker.submitted)])
        t.start(); t.join()
        await asyncio.wait_for(task, 2.0)
        assert got == [("One.", 1.0), ("Two.", 2.0)]
    asyncio.run(run())


def test_pipeline_skips_phrases_dropped_by_barge_in():
    async def run():
        worker, got = FakeWorker(), []
        task = asyncio.create_task(run_pipeline(
            FakeLLM(["One. ", "Two."]), FakeTTS(), worker, lambda p, ts: got.append(p)))
        await wait_for_phrases(worker, 2)
        worker.submitted[0][1].set_result(1.0)
        worker.submitted[1][1].set_result(None)
        await asyncio.wait_for(task, 2.0)
        assert got == ["One."]
    asyncio.run(run())


def test_llm_error_mid_reply_after_scheduled_phrases():
    """AK5: phrases already submitted are scheduled and reported; then the error."""
    from voicechat.reply_pipeline import ReplyError

    async def run():
        turn, sent, clock = make_state()
        worker = FakeWorker()

        def on_phrase(phrase, ts):
            sent.append({"who": "avatar", "text": phrase})
            clock.audio_end = ts + 1.0
            turn.phrase_scheduled(ts)

        turn.turn_started()
        task = asyncio.create_task(run_pipeline(
            FakeLLM(["One. ", "Two. "], error=RuntimeError("LLM HTTP 500")), FakeTTS(), worker, on_phrase))
        task.add_done_callback(lambda t: turn.turn_finished(t.exception().code))
        await wait_for_phrases(worker, 2)
        await asyncio.sleep(0.05)
        assert not task.done(), "pipeline raised while phrases were still unscheduled"
        worker.submitted[0][1].set_result(1.0)
        worker.submitted[1][1].set_result(2.0)
        try:
            await asyncio.wait_for(task, 2.0)
            raise AssertionError("no ReplyError")
        except ReplyError as e:
            assert e.code == "llm"
        await asyncio.sleep(0)            # done-callback
        clock.cursor = 1.5
        turn.update()
        assert states(sent) == ["thinking", "avatar", "avatar", "speaking"]
        clock.cursor = 3.0
        turn.update()
        assert states(sent) == ["thinking", "avatar", "avatar", "speaking", "llm", "idle"]
    asyncio.run(run())


def test_tts_error_is_reported_as_tts():
    from voicechat.reply_pipeline import ReplyError

    async def run():
        worker = FakeWorker()
        task = asyncio.create_task(run_pipeline(FakeLLM(["One. ", "Two. ", "Three."]), FakeTTS(fail_on="Two"), worker))
        await wait_for_phrases(worker, 1)
        worker.submitted[0][1].set_result(1.0)
        try:
            await asyncio.wait_for(task, 2.0)
            raise AssertionError("no ReplyError")
        except ReplyError as e:
            assert e.code == "tts"
        assert len(worker.submitted) == 1, "reply went on after the TTS failed"
    asyncio.run(run())


def test_unexpected_error_waits_for_open_phrases():
    """Any failure, not just ReplyError: phrases already submitted are reported first."""
    async def run():
        worker, got = FakeWorker(), []

        class BrokenTTS(FakeTTS):
            async def stream(self, text):
                if "Two" in text:
                    yield "not audio"         # makes np.concatenate fail in speak_phrase
                else:
                    yield np.ones(2400, np.float32)
        task = asyncio.create_task(run_pipeline(
            FakeLLM(["One. ", "Two. "]), BrokenTTS(), worker, lambda p, ts: got.append(p)))
        await wait_for_phrases(worker, 1)
        await asyncio.sleep(0.05)
        assert not task.done(), "pipeline raised while a phrase was still unscheduled"
        worker.submitted[0][1].set_result(1.0)
        try:
            await asyncio.wait_for(task, 2.0)
            raise AssertionError("no error")
        except AssertionError:
            raise
        except Exception:
            pass
        assert got == ["One."]
    asyncio.run(run())


def test_feature_error_is_reported_as_tts():
    from voicechat.reply_pipeline import ReplyError

    async def run():
        worker = FakeWorker()
        task = asyncio.create_task(run_pipeline(FakeLLM(["One."]), FakeTTS(), worker))
        await wait_for_phrases(worker, 1)
        worker.submitted[0][1].set_exception(RuntimeError("wav2vec broke"))
        try:
            await asyncio.wait_for(task, 2.0)
            raise AssertionError("no ReplyError")
        except ReplyError as e:
            assert e.code == "tts"
    asyncio.run(run())


def test_llm_without_first_text_times_out():
    from voicechat.reply_pipeline import ReplyError

    async def run():
        for llm in (FakeLLM(hang=True), FakeLLM()):       # never answers / answers nothing
            try:
                await asyncio.wait_for(run_pipeline(llm, FakeTTS(), FakeWorker(), first_text_timeout=0.2), 2.0)
                raise AssertionError("no ReplyError")
            except ReplyError as e:
                assert e.code == "llm"
    asyncio.run(run())


def test_llm_keepalive_lines_do_not_stop_the_timeout():
    """AK4 against the real client: a provider that keeps the line open with
    blank and comment lines sends no text, so the deadline must still fire."""
    from aiohttp import web
    from voicechat.llm import VLLMClient
    from voicechat.reply_pipeline import ReplyError

    async def completions(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        while True:
            await resp.write(b": keep-alive\n\n")
            await asyncio.sleep(0.05)

    async def run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        llm = VLLMClient(model="x", base_url=f"http://127.0.0.1:{port}/v1")
        t0 = asyncio.get_running_loop().time()
        try:
            await asyncio.wait_for(run_pipeline(llm, FakeTTS(), FakeWorker(), first_text_timeout=0.5), 5.0)
            raise AssertionError("no ReplyError")
        except ReplyError as e:
            assert e.code == "llm"
        finally:
            await llm.close()
            await runner.cleanup()
        assert 0.4 < asyncio.get_running_loop().time() - t0 < 2.0
    asyncio.run(run())


def test_cancelled_reply_leaves_worker_futures_alone():
    from voicechat.avatar_worker import _settle

    async def run():
        worker = FakeWorker()
        task = asyncio.create_task(run_pipeline(FakeLLM(["One. "], hang=True), FakeTTS(), worker))
        await wait_for_phrases(worker, 1)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        fut = worker.submitted[0][1]
        assert not fut.cancelled(), "cancelling the reply cancelled the worker's future"
        fut.set_result(1.0)               # the worker schedules it anyway: must not raise
        await asyncio.sleep(0.01)
        done = concurrent.futures.Future()
        done.cancel()
        _settle(done, 1.0)                # settling a finished future is harmless
        _settle(done, exc=RuntimeError("x"))
    asyncio.run(run())


# ---------- TTS + avatar worker ----------
def test_tts_stream_raises_producer_errors():
    from voicechat.tts import PhononTTS

    def broken(text):
        raise RuntimeError("phonon broke")
        yield

    async def run():
        tts = PhononTTS.__new__(PhononTTS)               # no model load
        tts._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        tts.sample_rate = 24000
        tts._blocking_stream = broken
        try:
            async for _ in tts.stream("Hello."):
                pass
            raise AssertionError("tts.stream swallowed the error")
        except RuntimeError as e:
            assert "phonon broke" in str(e)
        finally:
            tts._executor.shutdown(wait=False)
    asyncio.run(run())


def test_worker_futures():
    import torch
    from voicechat.avatar_worker_mlx import MLXAvatarWorker
    from voicechat.rings import AudioRing, FeatureRing

    def new_worker():
        w = MLXAvatarWorker(avatar_ref_tensor=torch.zeros(1, 3, 8, 8))
        w.pcm_ring, w.af_ring = AudioRing(None, 16000), FeatureRing(None, 25, 512)
        w.playhead = lambda: 1.0
        w.gen_horizon = 1.0
        return w
    pcm = np.ones(16000, np.float32)
    feats = lambda pcm_16k, n_frames, normalize: [np.ones((n_frames, 512), np.float32)]

    w = new_worker()                                     # scheduled: resolves to the play time
    w.pipe = types.SimpleNamespace(audio_features=feats)
    first, second = w.submit_tts("a", pcm), w.submit_tts("b", pcm)
    w._drain_tts_queue()
    assert first.result(0) == 1.0 and second.result(0) == 2.0

    def broken(*a, **kw):
        raise RuntimeError("wav2vec broke")
    w = new_worker()                                     # feature extraction fails
    w.pipe = types.SimpleNamespace(audio_features=broken)
    fut = w.submit_tts("a", pcm)
    w._drain_tts_queue()
    assert "wav2vec broke" in str(fut.exception(0))

    w = new_worker()                                     # barge-in: queued and in-flight phrases
    queued = w.submit_tts("a", pcm)
    in_flight = concurrent.futures.Future()
    epoch = w._tts_epoch
    w.barge_in(1.0)
    w._schedule_phrase(epoch, "b", np.ones((25, 512), np.float32), pcm, 0.0, "test", in_flight)
    assert queued.result(0) is None and in_flight.result(0) is None

    w = new_worker()                                     # a reply cancelled its future: worker survives
    w.pipe = types.SimpleNamespace(audio_features=broken)
    w.submit_tts("a", pcm).cancel()
    w._drain_tts_queue()

    w = new_worker()                                     # session loop crashed: queued phrases fail
    w._warmup = lambda: None
    w._run_loop = broken
    w.out_q = None
    stuck = w.submit_tts("a", pcm)
    w._session_ready.set()
    t = threading.Thread(target=w.run, daemon=True)
    t.start()
    assert "avatar session ended" in str(stuck.exception(5))
    w.shutdown()
    t.join(timeout=2)

    w = new_worker()                                     # next session drains leftovers
    left = w.submit_tts("a", pcm)
    w.start_session(None, w.af_ring, w.pcm_ring, None, lambda: 0.0)
    assert left.result(0) is None

    w = new_worker()                                     # queue full
    futs = [w.submit_tts("a", pcm) for _ in range(33)]
    assert futs[-1].exception(0) is not None and not futs[0].done()


# ---------- server wiring ----------
def test_turn_with_failing_stt():
    async def run():
        server, sess, sent = make_session()

        class STT:
            async def transcribe(self, audio):
                raise RuntimeError("stt broke")
        server.STT = STT()
        sess.turn.open()
        await server.handle_speech_start(sess, 0.0)
        await server.handle_turn(sess, np.zeros(16000, np.float32), 0.0, 1.0)
        assert sent == [
            {"type": "state", "value": "idle"},
            {"type": "state", "value": "listening"},
            {"type": "state", "value": "thinking"},
            {"type": "error", "code": "stt", "text": "Spracherkennung fehlgeschlagen"},
            {"type": "state", "value": "idle"},
        ], sent
    asyncio.run(run())


def test_turn_without_speech():
    async def run():
        server, sess, sent = make_session()

        class STT:
            async def transcribe(self, audio):
                return "  "
        server.STT = STT()
        await server.handle_turn(sess, np.zeros(16000, np.float32), 0.0, 1.0)
        assert sent == [
            {"type": "state", "value": "thinking"},
            {"type": "error", "code": "no_speech", "text": "Nichts verstanden"},
            {"type": "state", "value": "idle"},
        ], sent
    asyncio.run(run())


def test_turn_reply_outcomes():
    """handle_turn maps the reply task's outcome: ReplyError code, any other
    exception -> llm, cancelled (barge-in) -> no error. Always back to idle."""
    from voicechat.reply_pipeline import ReplyError

    async def run():
        server, _, _ = make_session()

        class STT:
            async def transcribe(self, audio):
                return "hello"
        server.STT = STT()
        server.AGENT = types.SimpleNamespace(G=None)
        real = server.reply_pipeline
        try:
            for outcome, code in ((ReplyError("llm"), "llm"), (ReplyError("tts"), "tts"),
                                  (ValueError("bug"), "llm"), (None, None)):
                async def fake_pipeline(*a, **kw):
                    if outcome is None:
                        await asyncio.sleep(3600)
                    raise outcome
                server.reply_pipeline = fake_pipeline
                _, sess, sent = make_session()
                await server.handle_turn(sess, np.zeros(16000, np.float32), 0.0, 1.0)
                if outcome is None:
                    sess.reply_task.cancel()             # before the task's first step
                await asyncio.sleep(0.01)
                want = ["thinking", "you"] + ([code] if code else []) + ["idle"]
                assert states(sent) == want, (outcome, sent)
        finally:
            server.reply_pipeline = real
    asyncio.run(run())


def test_avatar_text_carries_delay():
    async def run():
        server, sess, sent = make_session()

        class STT:
            async def transcribe(self, audio):
                return "hello"
        server.STT = STT()
        server.AGENT = types.SimpleNamespace(G=None)

        async def fake_pipeline(*a, on_phrase, **kw):
            on_phrase("Hi.", sess.playback_cursor() + 0.5)      # heard in 500 ms
            on_phrase("Late.", sess.playback_cursor() - 1.0)    # already due
        real, server.reply_pipeline = server.reply_pipeline, fake_pipeline
        try:
            await server.handle_turn(sess, np.zeros(16000, np.float32), 0.0, 1.0)
            await asyncio.sleep(0.01)
        finally:
            server.reply_pipeline = real
        hi, late = [m for m in sent if m.get("who") == "avatar"]
        assert hi["text"] == "Hi." and isinstance(hi["delayMs"], int) and 480 <= hi["delayMs"] <= 500, hi
        assert late["delayMs"] == 0, late
        sess.chat("avatar", "No time.")
        assert "delayMs" not in sent[-1]
    asyncio.run(run())


def test_speech_start_reports_listening_without_barge_in():
    async def run():
        server, sess, sent = make_session()
        sess.barge_in_enabled = False
        await server.handle_speech_start(sess, 0.0)
        assert sent == [{"type": "state", "value": "listening"}]
    asyncio.run(run())


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed", flush=True)
    sys.exit(1 if failed else 0)
