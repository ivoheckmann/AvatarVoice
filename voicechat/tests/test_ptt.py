"""
Tests for push-to-talk on the data channel (no GPU or models needed):

  {type: "mode", value: "ptt" | "open"}
  {type: "ptt", down: true | false}

Run with the server stopped (importing voicechat.server reopens logs/server.log):

    python -u voicechat/tests/test_ptt.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "avatarforcing"))

from voicechat.rings import AudioRing

SR = 16000
TOL = 0.05


# ---------- fakes ----------
class FakeChannel:
    readyState = "open"

    def __init__(self):
        self.sent = []

    def send(self, data):
        self.sent.append(json.loads(data))


class FakeWorker:
    block_time_ewma = 0.3

    def __init__(self):
        self.cuts = []

    def barge_in(self, cut_ts):
        self.cuts.append(cut_ts)


class FakeVAD:
    def __init__(self):
        self.calls = []

    def pause(self):
        self.calls.append("pause")

    def resume(self, ts):
        self.calls.append(("resume", ts))


class FakeSTT:
    """Records the audio it gets; `gate` holds transcribe until it is set."""
    def __init__(self, text="hello", error=None, gate=None):
        self.text, self.error, self.gate, self.audio = text, error, gate, []

    async def transcribe(self, audio):
        self.audio.append(audio)
        if self.gate:
            await self.gate.wait()
        if self.error:
            raise self.error
        return self.text


def make_session(mode="ptt", stt=None):
    """A real Session with fakes around it; the reply pipeline never returns."""
    from voicechat import server
    server.STT = stt or FakeSTT()
    server.AGENT = types.SimpleNamespace(G=None)
    server.AVATAR_WORKER = FakeWorker()

    async def pipeline(*a, **kw):
        await asyncio.sleep(3600)
    server.reply_pipeline = pipeline
    server.PTT_TAIL_S, server.PTT_MIN_HOLD_S, server.PTT_MAX_TURN_S = 0.1, 0.15, 25.0
    sess = server.Session("t")
    sess.chat_ch = FakeChannel()
    sess.vad = FakeVAD()
    server.set_mode(sess, mode)
    sess.chat_ch.sent.clear()
    return server, sess, sess.chat_ch.sent


def states(sent):
    return [m["value"] if m.get("type") == "state" else m.get("code") or m.get("who") for m in sent]


async def feed(sess, level, seconds):
    """Mic frames of 20 ms at a constant level, in real time, the way consume_mic writes them."""
    from voicechat import server
    t_start = sess.now()
    for i in range(round(seconds / 0.02)):
        await asyncio.sleep(max(0.0, t_start + (i + 1) * 0.02 - sess.now()))   # no drift
        samples = np.full(320, level, np.float32)
        if sess.mic_muted or (sess.mode == "ptt" and sess.ptt_from is None):
            samples = np.zeros_like(samples)
        ring = sess.user_audio_ring
        ring.write(samples, start_ts=server.mic_start_ts(ring, sess.now() - 0.02))


async def settle():
    await asyncio.sleep(0.02)


# ---------- mode ----------
def test_ptt_messages_do_nothing_without_mode():
    async def run():
        server, sess, sent = make_session(mode="open")
        server.ptt_press(sess)
        server.ptt_release(sess)
        assert sent == [] and sess.ptt_from is None and sess.ptt_task is None
        assert sess.vad.calls == [] and server.AVATAR_WORKER.cuts == []
    asyncio.run(run())


def test_mode_switch_pauses_and_resumes_vad():
    async def run():
        server, sess, sent = make_session(mode="open")
        server.set_mode(sess, "walkie")                 # unknown value
        server.set_mode(sess, "open")                   # same value
        assert sess.vad.calls == [] and sess.mode == "open"
        server.set_mode(sess, "ptt")
        assert sess.vad.calls == ["pause"]
        server.set_mode(sess, "ptt")
        assert sess.vad.calls == ["pause"]
        await asyncio.sleep(0.05)
        server.set_mode(sess, "open")
        kind, ts = sess.vad.calls[-1]
        assert kind == "resume" and abs(ts - sess.now()) < TOL, sess.vad.calls
    asyncio.run(run())


def test_mode_is_ignored_while_key_is_down():
    async def run():
        server, sess, sent = make_session()
        server.ptt_press(sess)
        server.set_mode(sess, "open")
        assert sess.mode == "ptt" and sess.vad.calls == ["pause"]
        sess.ptt_task.cancel()
    asyncio.run(run())


def test_same_mode_leaves_a_running_turn_alone():
    async def run():
        server, sess, sent = make_session(mode="open")
        await server.handle_speech_start(sess, 0.0)     # VAD turn in progress
        server.set_mode(sess, "open")
        assert states(sent) == ["listening"] and sess.vad.calls == []

        server, sess, sent = make_session()
        server.ptt_press(sess)
        await asyncio.sleep(0.2)
        server.ptt_release(sess)                        # now in the tail
        server.set_mode(sess, "ptt")
        assert states(sent) == ["listening"], sent
        await asyncio.sleep(0.15)
        assert states(sent) == ["listening", "thinking", "you"], sent
    asyncio.run(run())


def test_switch_to_ptt_ends_a_vad_turn():
    async def run():
        server, sess, sent = make_session(mode="open")
        await server.handle_speech_start(sess, 0.0)
        server.set_mode(sess, "ptt")
        assert states(sent) == ["listening", "idle"], sent
    asyncio.run(run())


# ---------- key down ----------
def test_press_starts_the_window_and_cuts_the_reply():
    async def run():
        server, sess, sent = make_session()
        sess.barge_in_enabled = False                   # only applies to mode "open"
        sess.reply_task = asyncio.create_task(asyncio.sleep(3600))
        await asyncio.sleep(0.2)
        server.ptt_press(sess)
        now = sess.now()
        assert abs(sess.ptt_from - (now - 0.1)) < 0.01, (sess.ptt_from, now)
        assert sent == [{"type": "state", "value": "listening"}], sent
        assert len(server.AVATAR_WORKER.cuts) == 1
        await settle()
        assert sess.reply_task.cancelled()
        server.ptt_press(sess)                          # repeated down: nothing
        assert len(server.AVATAR_WORKER.cuts) == 1
        sess.ptt_task.cancel()
    asyncio.run(run())


def test_press_drops_a_turn_in_stt():
    for error in (None, RuntimeError("stt broke")):
        async def run():
            gate = asyncio.Event()
            server, sess, sent = make_session(stt=FakeSTT(error=error, gate=gate))
            turn = asyncio.create_task(server.handle_turn(sess, np.zeros(SR, np.float32), 0.0, 1.0))
            await settle()
            server.ptt_press(sess)
            gate.set()
            await turn
            assert states(sent) == ["thinking", "listening"], sent
            assert sess.reply_task is None
            await asyncio.sleep(0.05)
            server.ptt_release(sess)                    # short tap
            assert states(sent) == ["thinking", "listening", "idle"], sent
        asyncio.run(run())


def test_press_drops_a_turn_in_stt_then_next_turn_runs():
    async def run():
        gate = asyncio.Event()
        server, sess, sent = make_session(stt=FakeSTT(gate=gate))
        turn = asyncio.create_task(server.handle_turn(sess, np.zeros(SR, np.float32), 0.0, 1.0))
        await settle()
        server.ptt_press(sess)
        gate.set()
        await turn
        await asyncio.sleep(0.2)
        server.ptt_release(sess)
        await asyncio.sleep(0.15)
        assert states(sent) == ["thinking", "listening", "thinking", "you"], sent
        sess.reply_task.cancel()
        await settle()
        assert states(sent)[-1] == "idle", sent
    asyncio.run(run())


def test_press_right_after_the_tail_drops_that_turn():
    async def run():
        server, sess, sent = make_session()
        server.ptt_press(sess)
        await asyncio.sleep(0.2)
        server.ptt_release(sess)
        tail = sess.ptt_task
        while not tail.done():                          # stop the moment the tail has ended,
            await asyncio.sleep(0)                      # before its handle_turn task has run
        server.ptt_press(sess)
        await settle()
        assert states(sent) == ["listening"], sent
        assert server.STT.audio == []
        sess.ptt_task.cancel()
    asyncio.run(run())


def test_press_during_the_tail_drops_that_turn():
    async def run():
        server, sess, sent = make_session()
        server.ptt_press(sess)
        await asyncio.sleep(0.2)
        server.ptt_release(sess)
        await asyncio.sleep(0.03)
        server.ptt_press(sess)
        first_from = sess.ptt_from
        await asyncio.sleep(0.15)                       # the old tail would have fired by now
        assert server.STT.audio == [] and sess.ptt_from == first_from
        assert states(sent) == ["listening"], sent
        sess.ptt_task.cancel()
    asyncio.run(run())


# ---------- key up ----------
def test_release_hands_the_window_to_stt():
    async def run():
        server, sess, sent = make_session()
        mic = asyncio.create_task(feed(sess, 0.5, 1.0))
        await asyncio.sleep(0.2)
        server.ptt_press(sess)
        await asyncio.sleep(0.3)
        server.ptt_release(sess)
        assert states(sent) == ["listening"]            # nothing until the tail is over
        await asyncio.sleep(0.15)
        await mic
        assert states(sent) == ["listening", "thinking", "you"], sent
        (audio,) = server.STT.audio
        assert abs(audio.size / SR - (0.1 + 0.3 + 0.1)) < TOL, audio.size / SR
        assert np.all(audio[: int(0.05 * SR)] == 0)     # pre-roll: the window was closed
        assert np.all(audio[-int(0.25 * SR):-int(0.08 * SR)] == 0.5)   # held + tail: real audio
        assert sess.ptt_from is None and sess.ptt_task is None
    asyncio.run(run())


def test_short_tap_only_returns_to_idle():
    async def run():
        server, sess, sent = make_session()
        sess.reply_task = asyncio.create_task(asyncio.sleep(3600))
        server.ptt_press(sess)
        await asyncio.sleep(0.05)
        server.ptt_release(sess)
        await asyncio.sleep(0.2)
        assert states(sent) == ["listening", "idle"], sent
        assert sess.reply_task.cancelled() and len(server.AVATAR_WORKER.cuts) == 1
        assert server.STT.audio == [] and sess.ptt_from is None and sess.ptt_task is None
    asyncio.run(run())


def test_turn_ends_after_the_limit_without_release():
    async def run():
        server, sess, sent = make_session()
        server.PTT_MAX_TURN_S = 0.3
        await asyncio.sleep(0.2)
        server.ptt_press(sess)
        await asyncio.sleep(0.3 + 0.1 + 0.1)
        assert states(sent) == ["listening", "thinking", "you"], sent
        (audio,) = server.STT.audio
        assert abs(audio.size / SR - (0.1 + 0.3 + 0.1)) < TOL, audio.size / SR
        server.ptt_release(sess)                        # the late release does nothing
        await asyncio.sleep(0.15)
        assert len(server.STT.audio) == 1 and states(sent)[-1] == "you", sent
    asyncio.run(run())


# ---------- mic ----------
class FakeMicTrack:
    """20 ms frames of 48 kHz mono at a constant level, in real time."""
    def __init__(self, level, n_frames):
        self.level, self.n_frames, self.i, self.t_start = level, n_frames, 0, None

    async def recv(self):
        import av
        import time
        if self.i == self.n_frames:
            raise RuntimeError("ended")
        if self.t_start is None:
            self.t_start = time.perf_counter()
        self.i += 1                                     # paced on the clock: no drift
        await asyncio.sleep(max(0.0, self.t_start + self.i * 0.02 - time.perf_counter()))
        frame = av.AudioFrame.from_ndarray(np.full((1, 960), self.level, np.float32),
                                           format="flt", layout="mono")
        frame.sample_rate = 48000
        return frame


def test_mic_is_zeroed_outside_the_window():
    async def run():
        server, sess, sent = make_session()
        mic = asyncio.create_task(server.consume_mic(FakeMicTrack(0.5, 50), sess))
        await asyncio.sleep(0.3)
        server.ptt_press(sess)
        t_down = sess.now()
        await asyncio.sleep(0.3)
        server.ptt_release(sess)
        await mic
        ring = sess.user_audio_ring
        assert np.all(ring.read_window(0.0, t_down - 0.06) == 0)
        inside = ring.read_window(t_down + 0.06, t_down + 0.3)
        assert np.all(np.abs(inside - 0.5) < 1e-3), inside[:5]
        t_closed = t_down + 0.3 + 0.1                   # release + tail
        assert ring.write_ts > t_closed + 0.15
        assert np.all(ring.read_window(t_closed + 0.06, ring.write_ts) == 0)

        server, sess, sent = make_session(mode="open")  # mode "open": untouched
        await server.consume_mic(FakeMicTrack(0.5, 10), sess)
        ring = sess.user_audio_ring
        got = ring.read_window(ring.write_ts - 0.15, ring.write_ts)
        assert np.all(np.abs(got - 0.5) < 1e-3)
    asyncio.run(run())


def test_ring_ahead_of_the_clock_after_a_burst():
    """Frames that arrive in a burst are appended back to back, so the ring runs
    ahead of the session clock. Closed window: the ring falls back to the clock.
    Open window: the turn is read up to the ring's end."""
    async def run():
        server, sess, sent = make_session()
        ring = sess.user_audio_ring
        ring.write(np.zeros(SR // 2, np.float32), start_ts=sess.now())     # 0.5 s ahead
        await server.consume_mic(FakeMicTrack(0.5, 35), sess)
        assert ring.write_ts <= sess.now() + 0.03, (ring.write_ts, sess.now())

        server.ptt_press(sess)
        await server.consume_mic(FakeMicTrack(0.5, 10), sess)
        ring.write(np.full(SR // 2, 0.25, np.float32))                     # burst inside the window
        server.ptt_release(sess)
        await asyncio.sleep(0.15)
        (audio,) = server.STT.audio
        assert np.count_nonzero(audio == 0.25) == SR // 2, np.count_nonzero(audio == 0.25)
    asyncio.run(run())


def test_mic_closed_between_two_presses():
    """The app closes the mic between presses: no frames arrive. The second turn
    must hold only its own audio, not the pause and not the first turn."""
    async def run():
        server, sess, sent = make_session()
        for level in (0.5, -0.5):
            server.ptt_press(sess)
            await feed(sess, level, 0.3)
            server.ptt_release(sess)
            await feed(sess, level, 0.08)               # the app's tail, then the mic closes
            await asyncio.sleep(0.05)
            sess.reply_task.cancel()
            await asyncio.sleep(1.0)                    # mic closed
        first, second = server.STT.audio
        for audio in (first, second):
            assert abs(audio.size / SR - (0.1 + 0.3 + 0.1)) < 2 * TOL, audio.size / SR
        assert first.max() == 0.5 and first.min() == 0.0
        assert second.min() == -0.5 and second.max() == 0.0, (second.min(), second.max())
        assert np.count_nonzero(second) > 0.3 * SR
    asyncio.run(run())


def test_ring_skips_a_gap_longer_than_its_capacity():
    ring = AudioRing(capacity_seconds=30.0, sample_rate=SR)
    ring.write(np.ones(SR, np.float32), start_ts=0.0)
    ring.write(np.full(SR, 0.5, np.float32), start_ts=3600.0)      # an hour later
    assert ring._begin == 3600 * SR and abs(ring.write_ts - 3601.0) < 1e-6
    assert np.all(ring.read_window(3600.0, 3601.0) == 0.5)
    assert np.all(ring.read_window(3590.0, 3600.0) == 0)
    ring.write(np.ones(SR, np.float32), start_ts=3611.0)           # a short gap is still silence
    assert ring._begin == 3600 * SR and np.all(ring.read_window(3601.0, 3611.0) == 0)
    assert np.all(ring.read_window(3600.0, 3601.0) == 0.5)


# ---------- VAD ----------
def make_vad(ring, events):
    """A VADWorker without its models: any non-silent chunk is speech, Smart Turn always agrees."""
    import torch
    from voicechat.vad import TurnDetectorConfig, VADWorker, _State
    vad = VADWorker.__new__(VADWorker)
    vad.audio_ring, vad.cfg, vad.tag, vad.state = ring, TurnDetectorConfig(), "t", _State()
    vad._read_ts, vad.paused = 0.0, False

    def silero(chunk, sr):
        return torch.tensor(1.0)
    silero.reset_states = lambda: None
    vad._silero = silero
    vad._smart_turn_check = lambda end_ts: True

    async def on_sos(ts):
        events.append(("sos", ts))

    async def on_done(audio, start_ts, end_ts):
        events.append(("turn", start_ts, end_ts))
    vad.on_start_of_speech, vad.on_turn_complete = on_sos, on_done
    return vad


def test_paused_vad_fires_nothing_and_does_not_catch_up():
    async def run():
        ring, events = AudioRing(30.0, SR), []
        speech = np.concatenate([np.full(SR, 0.5, np.float32), np.zeros(SR, np.float32)])
        vad = make_vad(ring, events)
        task = asyncio.create_task(vad.run())

        ring.write(speech, start_ts=0.0)                # control: not paused
        await asyncio.sleep(0.3)
        assert [e[0] for e in events] == ["sos", "turn"], events

        events.clear()
        vad.pause()
        ring.write(speech)                              # speech while paused
        await asyncio.sleep(0.3)
        assert events == [] and vad._read_ts <= 2.0 + 0.032

        vad.resume(ring.write_ts)                       # back to "open": nothing is caught up
        ring.write(np.zeros(SR, np.float32))
        await asyncio.sleep(0.3)
        assert events == [], events

        ring.write(speech)                              # and it detects speech again
        await asyncio.sleep(0.3)
        assert [e[0] for e in events] == ["sos", "turn"] and events[0][1] >= 4.5, events
        task.cancel()
    asyncio.run(run())


def test_vad_task_created_before_the_switch_does_nothing():
    async def run():
        server, sess, sent = make_session(mode="open")
        real = server.VADWorker
        server.VADWorker = lambda **kw: types.SimpleNamespace(**kw)
        try:
            worker = server.make_vad(sess)
        finally:
            server.VADWorker = real
        sos = asyncio.create_task(worker.on_start_of_speech(0.0))    # as vad.py does
        turn = asyncio.create_task(worker.on_turn_complete(np.zeros(SR, np.float32), 0.0, 1.0))
        sess.vad = FakeVAD()
        server.set_mode(sess, "ptt")
        await asyncio.gather(sos, turn)
        assert states(sent) == ["idle"] and server.STT.audio == [], sent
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
