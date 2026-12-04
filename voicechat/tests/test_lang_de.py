"""
Tests for AF_LANG / AF_PERSONA_FILE and the German text handling (no network, no
GPU or models needed):

    python -u voicechat/tests/test_lang_de.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from voicechat.lang import get_lang, load_persona
from voicechat.llm import VLLMClient
from voicechat.reply_pipeline import _SPEAKABLE
from voicechat.stt import ParakeetMLXSTT
from voicechat.tts import PhononTTS, _expand_numbers, _expand_numbers_de

ENV_NAMES = ("AF_LANG", "AF_PERSONA_FILE")


@contextmanager
def env(**values):
    saved = {k: os.environ.pop(k, None) for k in ENV_NAMES}
    os.environ.update(values)
    try:
        yield
    finally:
        for k in ENV_NAMES:
            os.environ.pop(k, None)
        os.environ.update({k: v for k, v in saved.items() if v is not None})


def phrases(*fragments: str, lang: str = "de") -> list[str]:
    batch = VLLMClient.phrase_batcher(lang)
    out = [p for frag in fragments for p in batch(frag)]
    return out + batch.flush()


# ---------- AF_LANG ----------
def test_lang_defaults_to_english():
    with env():
        assert get_lang() == "en"
    with env(AF_LANG=""):
        assert get_lang() == "en"
    with env(AF_LANG="de"):
        assert get_lang() == "de"


def test_unknown_lang_stops_the_start():
    with env(AF_LANG="fr"):
        try:
            get_lang()
            raise AssertionError("AF_LANG=fr accepted")
        except SystemExit as e:
            assert "fr" in str(e) and "de" in str(e) and "en" in str(e)


def test_models_per_language():
    assert "v2" in ParakeetMLXSTT.MODELS["en"][0] and ParakeetMLXSTT.MODELS["en"][2] == 8
    repo, revision, bits = ParakeetMLXSTT.MODELS["de"]
    assert repo == "mlx-community/parakeet-tdt-0.6b-v3" and len(revision) == 40 and bits is None
    assert PhononTTS.LANGS["en"]["model"] is None and PhononTTS.LANGS["en"]["voice"] == "Harper"
    de = PhononTTS.LANGS["de"]
    assert de["model"].startswith("hf://gradium/phonon-40m-de@") and de["voice"] == "Nele"


def test_download_list_follows_the_language():
    import download_models
    if not download_models.MAC:
        return
    with env():
        names = [it.name for it in download_models.items()]
        assert any("Parakeet v2" in n for n in names) and not any("phonon-40m-de" in n for n in names), names
    with env(AF_LANG="de"):
        de = {it.name: it for it in download_models.items()}
        assert any("Parakeet v3" in n for n in de) and not any("Parakeet v2" in n for n in de), list(de)
        voice = next(it for n, it in de.items() if "phonon-40m-de" in n)
        assert not voice.optional            # --check reports a missing token before the server starts
    # the pins are kept in two places
    assert ParakeetMLXSTT.MODELS["de"][:2] == download_models.PARAKEET_DE
    assert PhononTTS.LANGS["de"]["model"] == "hf://{}@{}".format(*download_models.PHONON_DE)


def test_tts_init_follows_language_and_voice_settings():
    from unittest import mock
    import voicechat.tts as tts_mod

    class FakeTTS:
        sample_rate = 24000
        def __init__(self, model=None, *, lang):
            self.model, self.lang, self.spoken = model, lang, []
        def stream(self, text, voice=None):
            self.spoken.append((text, voice))
            return iter([[0.0] * 10])

    saved = os.environ.pop("AF_TTS_VOICE", None)
    try:
        with mock.patch.object(tts_mod.ptts, "TTS", FakeTTS):
            with env(AF_LANG="de"):
                de = PhononTTS()
                os.environ["AF_TTS_VOICE"] = "Jette"
                assert PhononTTS().voice == "Jette" and PhononTTS(voice="Svea").voice == "Svea"
                del os.environ["AF_TTS_VOICE"]
            with env():
                en = PhononTTS()
        assert (de._tts.model, de._tts.lang, de.voice) == (PhononTTS.LANGS["de"]["model"], "de", "Nele")
        assert de._tts.spoken == [(PhononTTS.LANGS["de"]["warmup"], "Nele")]
        assert list(de._blocking_stream("13")) and de._tts.spoken[-1][0] == "dreizehn"
        assert (en._tts.model, en._tts.lang, en.voice) == (None, "en", "Harper")
        assert en._tts.spoken == [("Hello there.", "Harper")]
        assert list(en._blocking_stream("13")) and en._tts.spoken[-1][0] == "thirteen"
    finally:
        if saved is not None:
            os.environ["AF_TTS_VOICE"] = saved


# ---------- persona ----------
def test_persona_default_file_is_nancy():
    with env(AF_LANG="de"):
        text = load_persona()
    assert "Nancy" in text and "Deutsch" in text and " du" in text.lower()
    assert text == text.strip()


def test_persona_english_without_file_keeps_the_original_prompt():
    with env():
        assert load_persona() is None


def test_persona_file_is_configurable():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "p.md"
        p.write_text("Du bist Testy.\n")
        with env(AF_PERSONA_FILE=str(p)):                  # explicit file wins in English too
            assert load_persona() == "Du bist Testy."
    with env(AF_PERSONA_FILE="config/persona.md"):         # relative to the server root
        assert "Nancy" in load_persona()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "p.md"
        with env(AF_LANG="de", AF_PERSONA_FILE=str(Path(d) / "missing.md")):
            try:
                load_persona()
                raise AssertionError("missing persona file accepted")
            except SystemExit as e:
                assert "missing.md" in str(e)
        p.write_text("  \n")
        with env(AF_PERSONA_FILE=str(p)):
            try:
                load_persona()
                raise AssertionError("empty persona file accepted")
            except SystemExit as e:
                assert "empty" in str(e)


# ---------- numbers ----------
def test_german_numbers_are_spelled_out():
    for text, want in [
        ("0", "null"), ("1", "eins"), ("7", "sieben"), ("13 Äpfel", "dreizehn Äpfel"), ("16", "sechzehn"),
        ("17", "siebzehn"), ("21", "einundzwanzig"), ("30", "dreißig"), ("99", "neunundneunzig"),
        ("100", "einhundert"), ("101", "einhunderteins"), ("391", "dreihunderteinundneunzig"),
        ("1999", "eintausendneunhundertneunundneunzig"), ("2026", "zweitausendsechsundzwanzig"),
        ("23 mal 17", "dreiundzwanzig mal siebzehn"),
        ("12345 Schritte", "zwölf Tausend dreihundertfünfundvierzig Schritte"),   # ptts splits off the thousands
    ]:
        assert _expand_numbers_de(text) == want, (text, _expand_numbers_de(text))


def test_german_amounts_times_and_dates():
    for text, want in [
        ("12,50 €", "zwölf Komma fünfzig Euro"),
        ("3,5 Grad", "drei Komma fünf Grad"),
        ("1.500 Euro", "ein Tausend fünfhundert Euro"),
        ("um 14:30 Uhr", "um vierzehn Uhr dreißig"),
        ("um 9:05", "um neun Uhr fünf"),
        ("um 8:00 Uhr", "um acht Uhr"),
        ("um 1 Uhr", "um ein Uhr"), ("um 1 uhr", "um ein uhr"), ("1 Euro", "ein Euro"),
        ("um 14.30 Uhr", "um vierzehn Uhr dreißig"), ("um 14:30 uhr", "um vierzehn Uhr dreißig"),
        ("Es steht 2:10", "Es steht zwei:zehn"),           # not a time
        ("1,05 €", "eins Komma null fünf Euro"), ("3,14159", "drei Komma eins vier eins fünf neun"),
        ("bis 5. Juni", "bis fünften Juni"), ("Montag, 3. Dezember", "Montag, dritten Dezember"),
        ("vom 3. bis 5. Mai", "vom dritten bis fünften Mai"),
        ("Am 3. Dezember 2026", "Am dritten Dezember zweitausendsechsundzwanzig"),
        ("Heute ist der 3. Dezember.", "Heute ist der dritte Dezember."),
        ("vom 1. Mai bis zum 31. Juli", "vom ersten Mai bis zum einunddreißigsten Juli"),
        ("der 7. März, der 8. April, der 20. Juni", "der siebte März, der achte April, der zwanzigste Juni"),
    ]:
        assert _expand_numbers_de(text) == want, (text, _expand_numbers_de(text))


def test_english_numbers_stay_as_in_the_original():
    assert _expand_numbers("13 apples, 1999") == "thirteen apples, one thousand nine hundred ninety-nine"
    assert PhononTTS._expand("21") == "twenty-one"         # tests build PhononTTS without __init__
    assert PhononTTS.LANGS["en"]["expand"] is _expand_numbers
    assert PhononTTS.LANGS["de"]["expand"] is _expand_numbers_de


# ---------- phrase boundaries ----------
def test_dates_and_abbreviations_are_not_split():
    assert phrases("Wir sehen uns am 3. Dezember. Bis dann!") == ["Wir sehen uns am 3. Dezember.", "Bis dann!"]
    assert phrases("Nimm z. B. Äpfel, d. h. Obst.") == ["Nimm z. B. Äpfel,", "d. h. Obst."]


def test_streamed_date_stays_whole_and_is_spelled_out():
    got = phrases("Das ist am ", "3", ".", " Dez", "ember", ". Passt", " das?")
    assert got == ["Das ist am 3. Dezember.", "Passt das?"], got
    assert _expand_numbers_de(got[0]) == "Das ist am dritten Dezember."


def test_ordinary_sentences_still_split():
    assert phrases("Hallo! Wie geht es dir? Gut, danke.") == ["Hallo!", "Wie geht es dir?", "Gut,", "danke."]
    assert phrases("Das ist Plan B. Dann los.") == ["Das ist Plan B.", "Dann los."]
    assert phrases("Das war's. Tschüss!") == ["Das war's.", "Tschüss!"]
    # known price: a sentence ending in a digit waits for the next boundary
    assert phrases("Es ist 3. Ich gehe.") == ["Es ist 3. Ich gehe."]


def test_english_boundaries_stay_as_in_the_original():
    with env():
        batch = VLLMClient.phrase_batcher()                # language from AF_LANG
        assert batch("I am 30. So do I. Like on Dec 3. Bye") == ["I am 30.", "So do I.", "Like on Dec 3."]
    assert phrases("z. B. so", lang="en") == ["z.", "B.", "so"]


# ---------- speakable ----------
def test_umlauts_are_speakable():
    for text in ("Ö!", "äöü", "ß", "Ja.", "42"):
        assert _SPEAKABLE.search(text), text
    for text in ("…", "!?", " - ", "_", ""):
        assert not _SPEAKABLE.search(text), text


# ---------- warm-up ----------
def test_warmup_text_per_language():
    assert PhononTTS.LANGS["en"]["warmup"] == "Hello there."
    de = PhononTTS.LANGS["de"]["warmup"]
    assert de != PhononTTS.LANGS["en"]["warmup"] and "Hallo" in de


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
    sys.exit(1 if failed else 0)
