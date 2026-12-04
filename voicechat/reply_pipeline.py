"""
reply_pipeline: run LLM → Phonon TTS → wav2vec batch → write to avatar rings.

Runs as an asyncio task. On barge-in the surrounding code cancels this task;
the cancellation propagates through the generators cleanly.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os as _os
import sys as _sys
import time
from typing import Callable

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
import torch

from voicechat.llm import VLLMClient
from voicechat.tts import PhononTTS, resample_24k_to_16k
from voicechat.rings import AudioRing, FeatureRing

log = logging.getLogger("af-reply")


import re as _re
_SPEAKABLE = _re.compile(r"[^\W_]")   # any letter or digit, not only ASCII ("Ö!")
# Strip emoji + pictographic symbols before TTS. Phonon ignores them, but
# other TTS engines sometimes vocalize the emoji name ("sparkle emoji"),
# which is never what you want in a voice chat. Coverage: Misc Symbols
# (U+2600–26FF), Dingbats (U+2700–27BF), and the Supplementary Planes
# where most emoji live (U+1F000–1FFFF). Also strip variation selectors.
_EMOJI = _re.compile(
    r"[\U0001F000-\U0001FFFF☀-➿️‍]+"
)


def _strip_emoji(text: str) -> str:
    return _EMOJI.sub("", text)


# How long the LLM may take to produce its first text. Its HTTP read timeout only
# covers a single read, so a provider that keeps the line open with blank lines
# would never trip it.
LLM_FIRST_TEXT_TIMEOUT_S = 20.0


class ReplyError(Exception):
    """A reply step failed. `code` is the data-channel error code: "llm" or "tts"
    (feature extraction in the avatar worker counts as "tts"); `text` replaces the
    code's standard message for the app, if set."""
    def __init__(self, code: str, text: str | None = None):
        super().__init__(code)
        self.code = code
        self.text = text


async def speak_phrase(
    phrase: str,
    tts: PhononTTS,
    af_model,
    feat_ring: FeatureRing,
    pcm_ring: AudioRing,
    now_fn: Callable[[], float],
    device: str = "cuda",
    worker=None,   # AvatarWorker: if set, delegate wav2vec to worker thread
) -> concurrent.futures.Future | None:
    """Synthesize `phrase` → resample 24k→16k → submit to avatar worker for wav2vec + ring writes.

    Returns the future of AvatarWorker.submit_tts (resolves to the time the phrase
    is scheduled to play at), or None if there is nothing to speak."""
    if not _SPEAKABLE.search(phrase):
        log.info(f"skipping non-speakable phrase: chars={len(phrase)}")
        return
    # Strip emojis before TTS. Phonon ignores them silently; other backends
    # (e.g. some NeMo / piper configurations) vocalize them as the emoji
    # name. Belt-and-suspenders defensive hygiene.
    phrase_tts = _strip_emoji(phrase).strip() or phrase
    chunks = []
    try:
        async for c in tts.stream(phrase_tts):
            chunks.append(c)
    except Exception as e:
        raise ReplyError("tts") from e
    if not chunks:
        return
    audio_24k = np.concatenate(chunks)
    audio_16k = resample_24k_to_16k(audio_24k)
    if worker is not None:
        fut = worker.submit_tts(phrase, audio_16k)
        log.info(f"phrase chars={len(phrase)} audio={audio_16k.size/16000:.2f}s  (submitted to worker)")
        return fut

    # --- Legacy fallback (wav2vec on this thread) — not used in voice-chat demo ---
    n_video_frames = audio_16k.size * 25 // 16000
    if n_video_frames <= 0:
        return
    audio_16k = audio_16k[:n_video_frames * 640]
    t0 = time.perf_counter()
    audio_tensor = torch.from_numpy(audio_16k).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        feats = af_model.audio_encoder.inference(audio_tensor, seq_len=n_video_frames)
    feats_np = feats[0].float().cpu().numpy()
    t_wav2vec = (time.perf_counter() - t0) * 1000
    target_ts = max(feat_ring.write_ts, pcm_ring.write_ts, now_fn())
    feat_ring.write(feats_np, start_ts=target_ts)
    pcm_ring.write(audio_16k, start_ts=target_ts)
    log.info(f"phrase chars={len(phrase)} audio={audio_16k.size/16000:.2f}s  "
             f"wav2vec={t_wav2vec:.0f}ms  scheduled@{target_ts:.2f}")
    fut = concurrent.futures.Future()
    fut.set_result(target_ts)
    return fut


async def reply_pipeline(
    user_text: str,
    llm: VLLMClient,
    tts: PhononTTS,
    af_model,
    feat_ring: FeatureRing,
    pcm_ring: AudioRing,
    now_fn: Callable[[], float],
    device: str = "cuda",
    worker=None,
    on_phrase: Callable[[str, float], None] | None = None,
    first_text_timeout: float = LLM_FIRST_TEXT_TIMEOUT_S,
) -> None:
    """LLM → TTS → submit audio to avatar worker (wav2vec runs there).

    `on_phrase(phrase, target_ts)` fires on the event loop once the worker has
    scheduled a phrase to play at session time `target_ts`, so callers (e.g. the
    chat UI) stay in sync with what the avatar will actually say — phrases dropped
    by a barge-in are not reported.

    Raises ReplyError if the LLM, the TTS or the worker's feature extraction
    fails. Phrases submitted before the failure are still scheduled, and every
    on_phrase has fired by the time this returns or raises.
    """
    log.info(f"reply_pipeline: user chars={len(user_text)}")
    batcher = VLLMClient.phrase_batcher()
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    first_phrase_t = None
    n_phrases = 0
    n_open = 0                        # phrases submitted to the worker, not yet settled
    all_settled = asyncio.Event()
    all_settled.set()
    worker_errors: list[Exception] = []

    def _settled(phrase: str, fut: concurrent.futures.Future) -> None:
        nonlocal n_open
        try:
            target_ts = fut.result()
        except Exception as e:
            worker_errors.append(e)
        else:
            if target_ts is not None and on_phrase is not None:
                try: on_phrase(phrase, target_ts)
                except Exception:
                    log.exception("on_phrase callback failed")
        n_open -= 1
        if n_open == 0:
            all_settled.set()

    async def _handle(phrase: str) -> None:
        nonlocal first_phrase_t, n_phrases, n_open
        if worker_errors:
            raise ReplyError("tts") from worker_errors[0]
        if first_phrase_t is None:
            first_phrase_t = time.perf_counter() - t0
        n_phrases += 1
        fut = await speak_phrase(phrase, tts, af_model, feat_ring, pcm_ring, now_fn, device, worker=worker)
        if fut is None:
            return
        n_open += 1
        all_settled.clear()
        # The worker resolves the future on its own thread. Hop to the loop instead
        # of awaiting it: a cancelled reply must not cancel the worker's future.
        fut.add_done_callback(lambda f: loop.call_soon_threadsafe(_settled, phrase, f))

    try:
        stream = llm.stream(user_text).__aiter__()
        got_text = False
        try:
            while True:
                try:
                    frag = await asyncio.wait_for(anext(stream), None if got_text else first_text_timeout)
                except StopAsyncIteration:
                    break
                except Exception as e:
                    raise ReplyError("llm", getattr(e, "user_text", None)) from e
                got_text = True
                for phrase in batcher(frag):
                    await _handle(phrase)
            if not got_text:
                raise ReplyError("llm")
            for phrase in batcher.flush():
                await _handle(phrase)
        except Exception:
            await all_settled.wait()
            raise
        finally:
            await stream.aclose()
        await all_settled.wait()
        if worker_errors:
            raise ReplyError("tts") from worker_errors[0]
        dt = time.perf_counter() - t0
        log.info(f"reply_pipeline done: {n_phrases} phrases in {dt*1000:.0f}ms  "
                 f"first-phrase-ready {first_phrase_t*1000 if first_phrase_t else -1:.0f}ms")
    except asyncio.CancelledError:
        log.info(f"reply_pipeline cancelled (barge-in). had delivered {n_phrases} phrases.")
        raise


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "avatarforcing"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    async def main():
        # Need the AvatarForcing model's audio_encoder
        from inference import InferenceAgent
        from omegaconf import OmegaConf
        class Opt: pass
        opt = Opt()
        cfg = OmegaConf.load("configs/inference.yaml")
        for k, v in cfg.items(): setattr(opt, k, v)
        opt.infer_config="configs/inference.yaml"; opt.mae_ckpt_path="pretrained_dir/motion_autoencoder.pth"
        opt.ckpt_path="pretrained_dir/flow_transformer.pth"; opt.rank=0; opt.ngpus=1
        opt.result_dir="results/reply_test"; opt.compile=False; opt.warmup=0
        os.makedirs(opt.result_dir, exist_ok=True)
        agent = InferenceAgent(opt)

        llm = VLLMClient(model="cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit")
        tts = PhononTTS()
        feat_ring = FeatureRing(capacity_seconds=30.0, fps=25, dim=512)
        pcm_ring  = AudioRing(capacity_seconds=30.0, sample_rate=16000)
        now = lambda: time.monotonic()
        t_start = now()
        now_rel = lambda: now() - t_start

        for turn in ["Hi!", "Tell me a one-sentence fun fact about octopuses."]:
            await reply_pipeline(turn, llm, tts, agent.G, feat_ring, pcm_ring, now_rel)
            print(f"\n[feat_ring write_ts={feat_ring.write_ts:.2f}]")
            print(f"[pcm_ring write_ts={pcm_ring.write_ts:.2f}]")
        await llm.close()
    asyncio.run(main())
