"""Local, constrained speech recognition for well-separated synthetic menu words."""

import re
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MENU = ("tomato", "cucumber", "carrot")
VOCAB = (*MENU, "and", "or", "without", "please")


@dataclass(frozen=True)
class Ticket:
    transcript: str
    items: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    clarify: str = ""

    def as_dict(self):
        return asdict(self)


def parse(text):
    """Fail closed on unconsumed input, ambiguous scope or contradictory requests."""

    def hold(reason):
        return Ticket(text, clarify=reason)

    if len(text) > 180:
        return hold("Please give one short order.")
    raw = re.sub(r"[,]", " and ", text.lower().strip().rstrip(".!"))
    words = raw.split()
    if "or" in words:
        return hold("Which ingredient would you like? Say “and” for both.")
    if words[:1] == ["please"]:
        words.pop(0)
    if words[:1] == ["salad"]:
        words.pop(0)
    if words[:1] == ["with"]:
        words.pop(0)
    if words[-1:] == ["please"]:
        words.pop()
    items, excluded = [], []
    expect_item, omitting = True, False
    for word in words:
        if expect_item:
            if word not in MENU:
                return hold("Choose tomato, cucumber or carrot.")
            if word in items or word in excluded:
                return hold("Please name each ingredient once, either in or out.")
            (excluded if omitting else items).append(word)
        elif word == "without" and not omitting:
            omitting = True
        elif word != "and" or omitting:
            return hold("Please list desired ingredients first, then one exclusion.")
        expect_item = not expect_item
    if expect_item or not items:
        return hold("Which ingredients should go on the plate?")
    return Ticket(text, tuple(items), tuple(excluded))


def segments(path):
    with wave.open(str(path), "rb") as w:
        if (
            w.getparams()[:3] != (1, 2, 16000)
            or not 1600 <= w.getnframes() <= 16000 * 10
        ):
            raise ValueError("Use 0.1–10 seconds of 16 kHz mono 16-bit PCM WAV.")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
        if len(pcm) != w.getnframes():
            raise ValueError("Truncated audio.")
    # 10 ms energy windows. Bridge consonants, split at pauses of ~150 ms.
    env = np.sqrt(np.mean(pcm[: len(pcm) // 160 * 160].reshape(-1, 160) ** 2, axis=1))
    active = np.flatnonzero(env > max(25, 0.022 * env.max()))
    if not active.size:
        raise ValueError("No audible order.")
    parts = np.split(active, np.flatnonzero(np.diff(active) > 15) + 1)
    if len(parts) > 8:
        raise ValueError("Too many words.")
    for part in parts:
        if not 7 <= part[-1] - part[0] <= 100:
            raise ValueError("Speak single menu words with clear pauses.")
        yield pcm[part[0] * 160 : (part[-1] + 1) * 160]


def features(pcm):
    # Log band energies, normalized to suppress sensitivity to gain. Resample
    # each word to a fixed number of slices for modest speaking-rate changes.
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 400)[::160]
    spec = abs(np.fft.rfft(frames * np.hanning(400), n=512))[:, :256]
    bands = np.sqrt((spec.reshape(len(spec), 32, 8) ** 2).sum(axis=2))
    energy = np.log1p(200 * bands / bands.max())
    return np.array(
        [
            np.interp(np.linspace(0, 1, 32), np.linspace(0, 1, len(col)), col)
            for col in energy.T
        ]
    )


def listen(path):
    # No filename, command-line hint or expected transcript enters the decoder.
    refs = {
        word: features(next(segments(ROOT / "samples/ref" / (word + ".wav"))))
        for word in VOCAB
    }
    evidence = []
    try:
        for pcm in segments(path):
            x = features(pcm)
            scores = sorted(
                (float(np.sqrt(np.mean((x - y) ** 2))), word)
                for word, y in refs.items()
            )
            (distance, word), (runner, _) = scores[:2]
            evidence.append(
                {
                    "word": word,
                    "distance": round(distance, 4),
                    "runner_up": round(runner, 4),
                }
            )
            if distance > 0.4 or distance > 0.65 * runner:
                return Ticket(
                    "", clarify="Unclear audio. Please repeat or type the order."
                ), evidence
    except (ValueError, wave.Error, EOFError) as exc:
        return Ticket("", clarify=f"Please repeat or type the order. {exc}"), evidence
    return parse(" ".join(row["word"] for row in evidence)), evidence
