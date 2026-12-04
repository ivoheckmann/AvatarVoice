"""
Tests for the LLM profiles (config/llm.toml), the key handling of the client and
what the launcher starts or downloads (no network, no GPU or models needed):

    python -u voicechat/tests/test_llm_profiles.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import httpx

from voicechat.llm import LLMError, VLLMClient
from voicechat.llm_profiles import load_env_file, load_profile

ENV_NAMES = ("AF_LLM_PROFILE", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "AF_TEST_A", "AF_TEST_B")


@contextmanager
def env(**values):
    """The LLM variables set to exactly `values`; the developer's shell must not leak in."""
    saved = {k: os.environ.pop(k, None) for k in ENV_NAMES}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def sse(*chunks) -> str:
    return "".join(f"{c if isinstance(c, str) else 'data: ' + json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def delta(text):
    return {"choices": [{"delta": {"content": text}}]}


def stream(llm: VLLMClient, handler) -> str:
    """Run one llm.stream() against `handler` instead of the network."""
    async def run():
        await llm._client.aclose()
        llm._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return "".join([f async for f in llm.stream("hi")])
        finally:
            await llm.close()
    return asyncio.run(run())


# ---------- profiles ----------
def test_config_has_the_three_profiles():
    with env():
        for name, local in (("local", True), ("openrouter", False), ("anthropic", False)):
            p = load_profile(name)
            assert p.base_url.startswith("http") and p.model and p.local is local, p
            assert bool(p.api_key_env) is not local, p


def test_profile_selection():
    with env():
        assert load_profile().name == "local"
    with env(AF_LLM_PROFILE="openrouter"):
        assert load_profile().name == "openrouter"
    with env(AF_LLM_PROFILE="nope"):
        try:
            load_profile()
            raise AssertionError("no ValueError")
        except ValueError as e:
            assert "nope" in str(e) and "openrouter" in str(e), e


def test_profile_needs_all_fields():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "llm.toml"
        path.write_text('[profiles.x]\nbase_url = "http://h/v1"\nmodel = "m"\n')
        try:
            load_profile("x", path)
            raise AssertionError("no ValueError")
        except ValueError as e:
            assert "api_key_env" in str(e) and "local" in str(e), e


def test_api_key_comes_from_the_environment():
    with env(OPENROUTER_API_KEY="sk-test"):
        assert load_profile("openrouter").api_key == "sk-test"
        assert load_profile("anthropic").api_key is None     # variable not set
        assert load_profile("local").api_key is None         # profile names no variable


def test_env_file():
    with tempfile.TemporaryDirectory() as d, env(AF_TEST_A="shell"):
        path = Path(d) / ".env"
        path.write_text('# comment\nAF_TEST_A=file\nAF_TEST_B="quoted"\n\nnot a line\n')
        load_env_file(path)
        assert os.environ["AF_TEST_A"] == "shell"            # already set: wins
        assert os.environ["AF_TEST_B"] == "quoted"
        load_env_file(Path(d) / "missing")                   # no file: fine


# ---------- client ----------
def test_stream_sends_bearer_key_and_profile_params():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=sse(delta("ok")))

    with env(OPENROUTER_API_KEY="sk-test"):
        llm = VLLMClient.from_profile(load_profile("openrouter"))
    assert stream(llm, handler) == "ok"
    body = json.loads(seen[0].content)
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert body["temperature"] == 0.7 and body["top_p"] == 0.95 and body["stream"] is True, body


def test_no_key_no_header_and_anthropic_gets_no_sampling_params():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=sse(delta("ok")))

    with env():
        llm = VLLMClient.from_profile(load_profile("anthropic"))
    stream(llm, handler)
    body = json.loads(seen[0].content)
    assert "authorization" not in seen[0].headers
    assert "temperature" not in body and "top_p" not in body, body


def test_warmup_sends_bearer_key():
    seen = {}
    real = httpx.post

    def fake_post(url, **kw):
        seen.update(url=url, **kw)
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    with env(ANTHROPIC_API_KEY="sk-ant-test"):
        llm = VLLMClient.from_profile(load_profile("anthropic"))
    httpx.post = fake_post
    try:
        llm.warmup()
    finally:
        httpx.post = real
        asyncio.run(llm.close())
    assert seen["headers"]["Authorization"] == "Bearer sk-ant-test", seen
    assert "temperature" not in seen["json"], seen


def test_stream_skips_what_carries_no_text():
    body = sse(": OPENROUTER PROCESSING", delta("a"), {"choices": []},
               {"choices": [{"delta": {"content": None}}]}, {"choices": [{"delta": {}}]}, delta("b"))
    assert stream(VLLMClient("m"), lambda request: httpx.Response(200, text=body)) == "ab"


def test_error_inside_the_stream_raises():
    body = sse(delta("a"), {"error": {"code": 502, "message": "provider down"},
                            "choices": [{"delta": {"content": ""}, "finish_reason": "error"}]})
    try:
        stream(VLLMClient("m"), lambda request: httpx.Response(200, text=body))
        raise AssertionError("no LLMError")
    except LLMError as e:
        assert e.status == 502 and e.user_text is None, e


# ---------- wrong key -> error on the data channel ----------
def test_wrong_key_ends_in_an_llm_error_with_a_text():
    from voicechat.reply_pipeline import ReplyError, reply_pipeline
    from voicechat.turn_state import ERROR_TEXT, TurnState

    async def run():
        llm = VLLMClient("m", api_key="wrong")
        await llm._client.aclose()
        llm._client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(401, json={"error": {"code": 401, "message": "No auth"}})))
        try:
            await reply_pipeline("hi", llm, None, None, None, None, lambda: 0.0)
            raise AssertionError("no ReplyError")
        except ReplyError as e:
            return e
        finally:
            await llm.close()

    err = asyncio.run(run())
    assert err.code == "llm" and err.text and err.text != ERROR_TEXT["llm"], vars(err)

    sent = []
    state = TurnState(sent.append, lambda: 0.0, lambda: 0.0)
    state.turn_started()
    state.turn_finished(err.code, err.text)
    assert sent[-2:] == [{"type": "error", "code": "llm", "text": err.text},
                         {"type": "state", "value": "idle"}], sent
    for status, word in ((402, "Guthaben"), (429, "Limit")):
        assert word in LLMError(status).user_text
    # 403 is also moderation, not only a key problem
    assert "Schlüssel" in err.text and LLMError(403).user_text is None and LLMError(500).user_text is None


def test_error_body_stays_out_of_the_exception():
    """A provider may echo the conversation in its error body; the exception text is logged."""
    for response in (httpx.Response(403, json={"error": {"code": 403, "message": "flagged: xylophone"}}),
                     httpx.Response(200, text=sse({"error": {"code": 403, "message": "flagged: xylophone"}}))):
        try:
            stream(VLLMClient("m"), lambda request: response)
            raise AssertionError("no LLMError")
        except LLMError as e:
            assert e.status == 403 and "xylophone" not in str(e), e


# ---------- launcher and downloads ----------
def test_launcher_starts_a_model_server_only_for_local_profiles():
    from voicechat import launcher

    with env():
        cmd = launcher.llm_server_cmd(load_profile("local"))
        assert load_profile("local").model in cmd and "8000" in cmd, cmd
        assert launcher.llm_server_cmd(load_profile("openrouter")) is None
        assert launcher.llm_server_cmd(load_profile("anthropic")) is None


def test_downloads_include_the_llm_only_for_local_profiles():
    import download_models

    def llm_items():
        return [it.name for it in download_models.items() if it.name.startswith("LLM")]

    with env():
        assert len(llm_items()) == 1 and load_profile("local").model in llm_items()[0]
    with env(AF_LLM_PROFILE="anthropic"):
        assert llm_items() == []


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
