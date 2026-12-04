"""
TTS worker: Phonon (31m-en, or 40m-de with AF_LANG=de) wrapped as an asyncio-callable streaming synth.

Phonon's native output is 24 kHz f32 mono. For the avatar's wav2vec we need
16 kHz, and for the browser's WebRTC audio track we want 48 kHz s16 stereo.
We resample lazily on demand at the consumption points.

Interface:
    tts = PhononTTS()
    async for chunk_24k in tts.stream("Hello there."):
        # chunk_24k is a 1-D np.float32 at 24 kHz
        ...
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import time
from typing import AsyncIterator, Iterator

import numpy as np
import ptts
import re as _re

from voicechat.lang import get_lang

log = logging.getLogger("af-tts")


# Phonon's digit pronunciation drags syllables and sounds unnatural
# ("13," synthesizes at 1.84 s vs. "thirteen," at 1.52 s and clearly mangled).
# Expand integers in [0, 9999] to their word form before handing text to the
# synth. Outside that range we leave alone — Phonon handles very large
# numbers reasonably if the caller has already spelled them out.
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]

def _int_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _TENS[t] if u == 0 else f"{_TENS[t]}-{_ONES[u]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {_int_to_words(r)}" if r else "")
    if n < 10000:
        th, r = divmod(n, 1000)
        return f"{_ONES[th]} thousand" + (f" {_int_to_words(r)}" if r else "")
    return str(n)

_INT_RE = _re.compile(r"\b\d+\b")

def _expand_numbers(text: str) -> str:
    def sub(m: _re.Match) -> str:
        n = int(m.group(0))
        return _int_to_words(n) if n < 10000 else m.group(0)
    return _INT_RE.sub(sub, text)


# German. ptts only rewrites amounts and decimals ("12,50 €" -> "12 Komma 50 Euro")
# and leaves plain integers as digits, so they are spelled out here: integers in
# [0, 9999], times ("14:30 Uhr") and the day before a month name ("am 3. Dezember").
# Known limits: years are read as plain numbers, "1 Katze" becomes "eins Katze".
_DE_ONES = ["null", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht",
            "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn",
            "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
_DE_TENS = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig",
            "achtzig", "neunzig"]
_DE_ORDINALS = {1: "erst", 3: "dritt", 7: "siebt", 8: "acht"}
_DE_MONTHS = ("Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|"
              "November|Dezember")

def _de_stem(n: int) -> str:
    """Compound form: 1 is "ein" ("einhundert", "einundzwanzig")."""
    if n < 20:
        return _DE_ONES[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _DE_TENS[t] if u == 0 else f"{_DE_ONES[u]}und{_DE_TENS[t]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_DE_ONES[h]}hundert" + (_de_stem(r) if r else "")
    th, r = divmod(n, 1000)
    return f"{_DE_ONES[th]}tausend" + (_de_stem(r) if r else "")

def _de_cardinal(n: int) -> str:
    return _de_stem(n) + ("s" if n % 100 == 1 else "")     # "eins", "einhunderteins"

def _de_ordinal(n: int) -> str:
    """Without the ending: "dritt", "zwanzigst"."""
    return _DE_ORDINALS.get(n) or _de_stem(n) + ("t" if n < 20 else "st")

# A time only where it is marked as one ("14:30 Uhr", "14.30 Uhr", "um 14:30"):
# "2:10" may be a score.
_DE_TIME_RE = _re.compile(r"\b(\d{1,2})[:.](\d{2})\s+Uhr\b|(?<=\bum )(\d{1,2}):(\d{2})\b", _re.IGNORECASE)
# The day before a month name, also the first one in "vom 3. bis 5. Mai":
# "der 3. Dezember" -> "der dritte", otherwise "dritten" (am, bis, ab, vom ...).
_DE_DAY_RE = _re.compile(rf"(\bder\s+)?\b(\d{{1,2}})\."
                         rf"(?=\s+(?:(?:bis|und|oder)\s+\d{{1,2}}\.\s+)?(?:{_DE_MONTHS})\b)", _re.IGNORECASE)
_DE_ONE_RE = _re.compile(r"\b1(?=\s+(?:Uhr|Euro|Cent|Grad|Prozent|Meter|Kilometer|Kilo|Liter|Jahr)\b)",
                         _re.IGNORECASE)
# ptts leaves "1,05" as "1 Komma 05": decimals with a leading zero or more than
# two places are read digit by digit.
_DE_DECIMALS_RE = _re.compile(r"(?<=\bKomma )(?:0\d+|\d{3,})\b")

def _de_time(m: _re.Match) -> str:
    hour, minute = m.group(1) or m.group(3), m.group(2) or m.group(4)
    return f"{hour} Uhr" + (f" {minute}" if int(minute) else "")

def _expand_numbers_de(text: str) -> str:
    text = ptts.normalize(text, lang="de")
    text = _DE_DECIMALS_RE.sub(lambda m: " ".join(_de_cardinal(int(d)) for d in m.group(0)), text)
    text = _DE_TIME_RE.sub(_de_time, text)
    text = _DE_DAY_RE.sub(lambda m: (m.group(1) or "") + _de_ordinal(int(m.group(2)))
                          + ("e" if m.group(1) else "en"), text)
    text = _DE_ONE_RE.sub("ein", text)
    def sub(m: _re.Match) -> str:
        n = int(m.group(0))
        return _de_cardinal(n) if n < 10000 else m.group(0)
    return _INT_RE.sub(sub, text)


class PhononTTS:
    # Named voices from the default Phonon catalog
    # (hf://gradium/phonon-voices). "Miles" is resonant/decisive, "Harper" is
    # the stock friendly American female. Changeable at runtime via set_voice.
    DEFAULT_VOICE_FEMALE = "Harper"
    DEFAULT_VOICE_MALE   = "Miles"

    # Per language (AF_LANG): model (None: ptts' default, phonon-31m-en), default
    # voice, warm-up text and how numbers are spelled out.
    LANGS = {
        "en": {"model": None, "voice": DEFAULT_VOICE_FEMALE, "warmup": "Hello there.",
               "expand": _expand_numbers},
        "de": {"model": "hf://gradium/phonon-40m-de@79cfc7b47fcfc0b666657b981eb366415023a862",
               "voice": "Nele", "warmup": "Hallo, schön, dass du da bist.",
               "expand": _expand_numbers_de},
    }
    _expand = staticmethod(_expand_numbers)

    def __init__(self, lang: str = None, voice: str = None):
        import os
        lang = lang or get_lang()
        cfg = self.LANGS[lang]
        self._expand = cfg["expand"]
        self.voice = voice or os.environ.get("AF_TTS_VOICE") or cfg["voice"]
        log.info(f"loading Phonon ({lang}, voice={self.voice})")
        t0 = time.perf_counter()
        self._tts = ptts.TTS(cfg["model"], lang=lang)
        self.sample_rate = self._tts.sample_rate   # 24000
        log.info(f"loaded in {time.perf_counter()-t0:.2f}s sr={self.sample_rate} voice={self.voice}")
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-tts")
        # Warm-up on the TTS thread: the first phrase otherwise takes ~0.5 s longer
        # to start, delaying the first reply of every session.
        t0 = time.perf_counter()
        self._executor.submit(lambda: sum(c.size for c in self._blocking_stream(cfg["warmup"]))).result()
        log.info(f"warmed up in {time.perf_counter()-t0:.2f}s")

    def set_voice(self, voice: str) -> None:
        """Change the active voice. New phrases submitted after this call use
        the new voice; in-flight generations are unaffected."""
        if voice and voice != self.voice:
            log.info(f"tts voice: {self.voice!r} → {voice!r}")
            self.voice = voice

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        """Produce chunks of f32 PCM at self.sample_rate. Called from the worker thread."""
        text = self._expand(text)
        for chunk in self._tts.stream(text, voice=self.voice):
            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if arr.size:
                yield arr

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Async wrapper: yields chunks of f32 PCM at Phonon's native sample rate."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=32)

        def producer():
            try:
                t0 = time.perf_counter()
                first_t = None
                total_samples = 0
                for chunk in self._blocking_stream(text):
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    total_samples += chunk.shape[0]
                    asyncio.run_coroutine_threadsafe(q.put(chunk), loop).result()
                asyncio.run_coroutine_threadsafe(q.put(None), loop).result()
                total_dt = time.perf_counter() - t0
                audio_dur = total_samples / self.sample_rate
                log.info(f"tts: chars={len(text)}  TTFA={first_t*1000 if first_t else -1:.0f}ms  "
                         f"produced {audio_dur:.2f}s audio in {total_dt*1000:.0f}ms (RTF={total_dt/max(audio_dur,1e-6):.2f})")
            except Exception as e:
                log.exception("tts producer crashed")
                asyncio.run_coroutine_threadsafe(q.put(e), loop).result()

        self._executor.submit(producer)
        while True:
            chunk = await q.get()
            if chunk is None:
                break
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


# ---- Fast resampler (polyphase via scipy or np) -------------------------------
def resample_24k_to_16k(audio_24k: np.ndarray) -> np.ndarray:
    """Phonon 24k → wav2vec 16k. Ratio 2:3."""
    from scipy import signal
    return signal.resample_poly(audio_24k, up=2, down=3).astype(np.float32)


def resample_24k_to_48k(audio_24k: np.ndarray) -> np.ndarray:
    """Phonon 24k → WebRTC 48k. Ratio 2:1."""
    from scipy import signal
    return signal.resample_poly(audio_24k, up=2, down=1).astype(np.float32)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    async def main():
        tts = PhononTTS()
        # Warm
        async for _ in tts.stream("Hello."): pass
        # Measured
        for text in ["Nice to meet you.", "The quick brown fox jumps over the lazy dog."]:
            async for _ in tts.stream(text): pass
    asyncio.run(main())
