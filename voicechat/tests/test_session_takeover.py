"""
Session takeover, AF_AVATAR and GET /client-config (no GPU or models needed).

  1. A new POST /offer sends the running session {type: "bye", reason: "replaced"},
     closes it completely and only then starts the new one. The old session's late
     cleanup must not end the new session (they share the one avatar worker).
  2. AF_AVATAR picks the avatar at startup; /set-avatar then answers but changes nothing.
  3. GET /client-config.

Run with the server stopped (importing voicechat.server reopens logs/server.log):

    python -u voicechat/tests/test_session_takeover.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "avatarforcing"))


# ---------- fakes ----------
class FakeWorker:
    block_time_ewma = 0.3
    gen_horizon = 0.0

    def __init__(self):
        self.calls = []
        self.avatar_ref = "rumi-tensor"

    def start_session(self, **kw):
        self.calls.append("start")

    def end_session(self):
        self.calls.append("end")

    def wait_idle(self, timeout):
        self.calls.append("wait_idle")
        return True

    def barge_in(self, cut_ts):
        pass


class FakeVAD:
    def __init__(self, **kw):
        pass

    async def run(self):
        await asyncio.sleep(3600)


class FakeLLM:
    def __init__(self):
        self.system_prompt = "default"
        self.resets = 0

    def reset(self):
        self.resets += 1


class FakeTTS:
    def __init__(self):
        self.voice = "Harper"

    def set_voice(self, voice):
        self.voice = voice


class FakeRequest:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


def load_server():
    from voicechat import server
    server.AGENT = types.SimpleNamespace(G=None)
    server.AVATAR_WORKER = FakeWorker()
    server.LLM, server.TTS = FakeLLM(), FakeTTS()
    server.VADWorker = FakeVAD
    server.OFFER_LOCK = asyncio.Lock()
    server.SESSIONS.clear(); server.PCS.clear()
    server.AVATAR_LOCKED = False
    server.PERSONA = None
    server.CURRENT_AVATAR = dict(server.AVATAR_CATALOG[0])
    server.AVATAR_TENSORS = {a["id"]: a["id"] + "-tensor" for a in server.AVATAR_CATALOG}
    return server


def body(resp) -> dict:
    return json.loads(resp.body)


async def connect(server):
    """A real aiortc client against server.offer(): (pc, received chat messages)."""
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pc.addTransceiver("audio", direction="recvonly")
    pc.addTransceiver("video", direction="recvonly")
    ch = pc.createDataChannel("chat")
    got = []
    ch.on("message", lambda m: got.append(json.loads(m)))
    await pc.setLocalDescription(await pc.createOffer())
    resp = await server.offer(FakeRequest({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}))
    await pc.setRemoteDescription(RTCSessionDescription(**body(resp)))
    return pc, got


async def until(cond, timeout=10.0):
    t0 = asyncio.get_running_loop().time()
    while not cond():
        assert asyncio.get_running_loop().time() - t0 < timeout, "timed out"
        await asyncio.sleep(0.02)


# ---------- takeover ----------
def test_new_offer_takes_over_and_old_cleanup_spares_the_new_session():
    async def run():
        server = load_server()
        worker = server.AVATAR_WORKER
        pc1, got1 = await connect(server)
        await until(lambda: {"type": "state", "value": "idle"} in got1)    # channel is up
        (old,) = server.SESSIONS.values()

        pc2, got2 = await connect(server)
        await until(lambda: {"type": "bye", "reason": "replaced"} in got1)
        (new,) = server.SESSIONS.values()
        assert new is not old and new.id != old.id
        assert old.closed and not new.closed
        assert worker.calls == ["wait_idle", "start", "end", "wait_idle", "start"], worker.calls
        await until(lambda: {"type": "state", "value": "idle"} in got2)

        # the old connection's state handler runs late, and once more by hand
        await until(lambda: old.pc.connectionState == "closed")
        await asyncio.sleep(0.1)
        await server.drop_session(old)
        assert worker.calls.count("end") == 1, worker.calls
        assert list(server.SESSIONS.values()) == [new] and not new.closed
        assert {"type": "bye", "reason": "replaced"} not in got2

        await server.drop_session(new)
        assert worker.calls.count("end") == 2 and not server.SESSIONS
        await pc1.close(); await pc2.close()
    asyncio.run(run())


def test_two_offers_at_once_leave_one_session():
    async def run():
        server = load_server()
        (pc1, _), (pc2, _) = await asyncio.gather(connect(server), connect(server))
        assert len(server.SESSIONS) == 1
        calls = server.AVATAR_WORKER.calls
        assert [c for c in calls if c != "wait_idle"] == ["start", "end", "start"], calls
        for s in list(server.SESSIONS.values()):
            await server.drop_session(s)
        await pc1.close(); await pc2.close()
    asyncio.run(run())


def test_offer_without_sdp_leaves_the_running_session_alone():
    async def run():
        server = load_server()
        pc1, got1 = await connect(server)
        (old,) = server.SESSIONS.values()
        resets = server.LLM.resets
        try:
            await server.offer(FakeRequest({"type": "offer"}))    # no sdp
            raise AssertionError("offer without sdp was accepted")
        except KeyError:
            pass
        assert list(server.SESSIONS.values()) == [old] and not old.closed
        assert server.LLM.resets == resets                        # history untouched
        await server.drop_session(old)
        await pc1.close()
    asyncio.run(run())


def test_unusable_sdp_leaves_no_half_session():
    """It gets as far as the takeover, so the old session is gone; the new one must be, too."""
    async def run():
        server = load_server()
        pc1, got1 = await connect(server)
        try:
            await server.offer(FakeRequest({"type": "offer", "sdp": "not an sdp"}))
            raise AssertionError("unusable sdp was accepted")
        except Exception as e:
            assert not isinstance(e, AssertionError), e
        assert not server.SESSIONS and not server.PCS
        calls = server.AVATAR_WORKER.calls
        assert calls.count("start") == calls.count("end") == 2, calls
        await until(lambda: not [t for t in threading.enumerate() if t.name.startswith("af-audio")], 2.0)
        await pc1.close()
    asyncio.run(run())


def test_turn_in_stt_starts_no_reply_after_close():
    async def run():
        server = load_server()
        release = asyncio.Event()

        class SlowSTT:
            async def transcribe(self, audio):
                await release.wait()
                return "hello"

        started = []

        async def pipeline(*a, **kw):
            started.append(a)
        server.STT, server.reply_pipeline = SlowSTT(), pipeline
        sess = server.Session("t")
        turn = asyncio.create_task(server.handle_turn(sess, np.zeros(16000, np.float32), 0.0, 1.0))
        await asyncio.sleep(0.02)
        await sess.close()
        release.set()
        await turn
        await asyncio.sleep(0.02)
        assert started == [] and sess.reply_task is None
    asyncio.run(run())


def test_worker_is_idle_only_after_the_session_loop_ended():
    from voicechat.avatar_worker_mlx import MLXAvatarWorker
    in_loop, leave = threading.Event(), threading.Event()

    class Worker(MLXAvatarWorker):
        def _warmup(self):
            pass

        def _run_loop(self):
            in_loop.set()
            leave.wait()          # a block still being computed after end_session

    w = Worker(avatar_ref_tensor=None)
    w.start()
    try:
        assert w.wait_idle(0.5)
        w.start_session(None, None, None, None, lambda: 0.0)
        assert in_loop.wait(2.0)
        w.end_session()
        assert not w.wait_idle(0.2), "idle while the old loop is still running"
        leave.set()
        assert w.wait_idle(2.0)
    finally:
        leave.set()
        w.shutdown()
        w.join(timeout=2)


# ---------- AF_AVATAR ----------
def snapshot(server):
    return (server.AVATAR_WORKER.avatar_ref, server.TTS.voice, server.LLM.system_prompt,
            server.LLM.resets, dict(server.CURRENT_AVATAR))


def test_set_avatar_switches_without_af_avatar():
    async def run():
        server = load_server()
        resp = await server.set_avatar(FakeRequest({"id": "ken", "name": "Bob"}))
        assert body(resp) == {"ok": True, "current": {"id": "ken", "file": "ken.jpg", "name": "Bob", "gender": "male"}}
        assert snapshot(server) == ("ken-tensor", "Miles",
                                    "You are Bob, a male voice-chat assistant. Reply briefly and conversationally.",
                                    1, body(resp)["current"])
    asyncio.run(run())


def start_locked(server, env):
    """What main() does around init_singletons."""
    with mock.patch.dict(os.environ):
        os.environ.pop("AF_AVATAR", None); os.environ.pop("AF_TTS_VOICE", None)
        os.environ.pop("AF_LANG", None)
        os.environ.update(env)
        locked = server._locked_avatar()
        if locked is not None:
            server._lock_avatar(locked)


def test_af_avatar_selects_at_startup_and_locks_set_avatar():
    async def run():
        server = load_server()
        start_locked(server, {"AF_AVATAR": "ken"})
        before = snapshot(server)
        assert before[:3] == ("ken-tensor", "Miles",
                              "You are Ken, a male voice-chat assistant. Reply briefly and conversationally.")
        resp = await server.set_avatar(FakeRequest({"id": "vicky", "name": "Eve"}))
        assert body(resp) == {"ok": True, "current": {"id": "ken", "file": "ken.jpg", "name": "Ken", "gender": "male"}}
        assert snapshot(server) == before
        assert body(await server.list_avatars(None))["current"] == "ken"
        assert (await server.set_avatar(FakeRequest({"id": "nobody"}))).status == 400
    asyncio.run(run())


def test_af_avatar_keeps_a_configured_voice():
    server = load_server()
    server.TTS.voice = "Custom"
    start_locked(server, {"AF_AVATAR": "ken", "AF_TTS_VOICE": "Custom"})
    assert server.TTS.voice == "Custom" and server.CURRENT_AVATAR["id"] == "ken"


def test_empty_af_tts_voice_counts_as_not_set():
    server = load_server()
    start_locked(server, {"AF_AVATAR": "ken", "AF_TTS_VOICE": ""})
    assert server.TTS.voice == "Miles"


def test_persona_and_german_voice_survive_avatar_changes():
    async def run():
        server = load_server()
        server.PERSONA = "Du bist Nancy."
        server.TTS.voice = "Nele"
        with mock.patch.dict(os.environ, {"AF_LANG": "de"}):
            resp = await server.set_avatar(FakeRequest({"id": "ken", "name": "Bob"}))
            assert body(resp)["current"]["id"] == "ken"
            assert snapshot(server)[:4] == ("ken-tensor", "Nele", "Du bist Nancy.", 1)
            start_locked(server, {"AF_AVATAR": "vicky", "AF_LANG": "de"})
            assert snapshot(server)[:4] == ("vicky-tensor", "Nele", "Du bist Nancy.", 2)
    asyncio.run(run())


def test_unknown_af_avatar_stops_the_start():
    server = load_server()
    try:
        start_locked(server, {"AF_AVATAR": "kelly"})
        raise AssertionError("unknown AF_AVATAR accepted")
    except SystemExit as e:
        assert "kelly" in str(e) and "rumi" in str(e)
    assert not server.AVATAR_LOCKED


# ---------- /client-config ----------
def test_client_config_on_the_lan():
    async def run():
        server = load_server()
        resp = await server.client_config(None)
        assert resp.content_type == "application/json"
        assert resp.text == '{"iceServers": [], "relayOnly": false, "maxTurnSeconds": 25}', resp.text
    asyncio.run(run())


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except BaseException as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed", flush=True)
    os._exit(1 if failed else 0)
