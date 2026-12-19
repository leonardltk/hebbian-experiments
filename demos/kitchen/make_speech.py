"""Produce synthetic speech only. No microphone access, network or robot code."""

import subprocess
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "samples"
WORDS = ["tomato", "cucumber", "carrot", "and", "or", "without", "please"]
ORDERS = {
    "garden": "tomato and cucumber please",
    "sunset": "carrot without tomato",
    "choice": "cucumber or carrot",
    "trio": "carrot and tomato and cucumber",
}


def speak(word, speed, directory):
    path = directory / f"{word}-{speed}.wav"
    subprocess.run(
        [
            "say",
            "-v",
            "Samantha",
            "-r",
            str(speed),
            "-o",
            path,
            "--data-format=LEI16@16000",
            word,
        ],
        check=True,
        timeout=10,
    )
    with wave.open(str(path)) as w:
        if w.getparams()[:3] != (1, 2, 16000) or w.getnframes() < 1600:
            raise ValueError("Local Samantha voice did not supply 16 kHz mono PCM")
        return w.readframes(w.getnframes())


def save(path, pcm):
    path.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(pcm)


def main():
    # Test utterances use a different rate from the seven reference sounds.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        ref = {word: speak(word, 165, Path(tmp)) for word in WORDS}
        test = {word: speak(word, 182, Path(tmp)) for word in WORDS}
        for word in WORDS:
            save(ROOT / "ref" / (word + ".wav"), ref[word])
        for stem, order in ORDERS.items():
            save(
                ROOT / "orders" / (stem + ".wav"),
                bytes(2 * 3520).join(test[word] for word in order.split()),
            )


if __name__ == "__main__":
    main()
