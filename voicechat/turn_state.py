"""
Avatar state for the `chat` data channel: idle / listening / thinking / speaking,
plus the error message that ends a failed turn.

Pure logic, driven from the event loop: the server reports turn events and calls
update() every few ms so the time-based transitions (first reply audio reached,
reply audio played out) are noticed at the playback cursor.
"""
from __future__ import annotations

from typing import Callable

ERROR_TEXT = {
    "stt": "Spracherkennung fehlgeschlagen",
    "llm": "Sprachmodell antwortet nicht",
    "tts": "Stimme fehlgeschlagen",
    "no_speech": "Nichts verstanden",
}


class TurnState:
    def __init__(self, send: Callable[[dict], None],
                 cursor_fn: Callable[[], float], audio_end_fn: Callable[[], float]):
        self._send = send
        self._cursor = cursor_fn          # audio playback cursor (session clock)
        self._audio_end = audio_end_fn    # end of the scheduled reply audio
        self.value: str | None = None     # last state sent
        self._listening = False           # a user turn is in progress
        self._busy = 0                    # turns in STT / LLM / TTS
        self._audio_from: float | None = None   # start of the first scheduled phrase
        self._spoke = False               # the cursor has reached _audio_from
        self._error: tuple[str, str] | None = None   # (code, text), held until the scheduled audio has played

    def open(self) -> None:
        """Data channel opened: send the current state once."""
        self.value = None
        self.update()

    def speech_started(self) -> None:
        self._listening = True
        self.update()

    def speech_cancelled(self) -> None:
        """The user's turn ended without anything to process (short tap, switch to push-to-talk)."""
        self._listening = False
        self.update()

    def turn_started(self) -> None:
        """End of the user's turn; STT and the reply follow."""
        self._listening = False
        self._busy += 1
        if self._cursor() >= self._audio_end():
            self._audio_from = None       # an earlier reply has played out (or was cut)
            self._spoke = False
        self.update()

    def phrase_scheduled(self, start_ts: float) -> None:
        if self._audio_from is None:
            self._audio_from = start_ts
        self.update()

    def turn_finished(self, error: str | None = None, text: str | None = None) -> None:
        """error: data-channel error code; text: its message, if not the standard one."""
        self._busy -= 1
        if error and self._error is None:
            self._error = (error, text or ERROR_TEXT[error])
        self.update()

    def update(self) -> None:
        cursor = self._cursor()
        audio_left = self._audio_from is not None and cursor < self._audio_end()
        active = self._busy > 0 or audio_left
        if not active:
            self._audio_from = None
            self._spoke = False
            if self._error:
                (code, text), self._error = self._error, None
                self._send({"type": "error", "code": code, "text": text})
                self.value = None         # an error is always followed by idle
                self._set("idle")
        if self._listening:
            self._set("listening")
        elif not active:
            self._set("idle")
        elif self._spoke or (self._audio_from is not None and cursor >= self._audio_from):
            # Sticky: stays through gaps between phrases and when the cursor
            # steps back (the playback delay adapts to the block time).
            self._spoke = True
            self._set("speaking")
        else:
            self._set("thinking")

    def _set(self, value: str) -> None:
        if value != self.value:
            self.value = value
            self._send({"type": "state", "value": value})
