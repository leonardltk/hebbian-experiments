"""Original, entirely synthesized accompaniment for the 12-second comet replay."""

import wave

import numpy as np


def soundtrack(path, metrics):
    rate = 48000
    audio = np.zeros(round(metrics["duration_s"] * rate))
    rng = np.random.default_rng(101)

    def add(start, sound):
        i = round(start * rate)
        if 0 <= i < len(audio):
            audio[i : i + len(sound)] += sound[: len(audio) - i]

    def mallet(start, note, gain, decay):
        t = np.arange(round(4 * decay * rate)) / rate
        phase = 2 * np.pi * (440 * 2 ** ((note - 69) / 12)) * t
        signal = np.sin(
            phase + 0.75 * np.sin(2 * phase) * np.exp(-10 * t)
        ) + 0.20 * np.sin(phase * 2.007)
        add(
            start,
            gain
            * signal
            * np.exp(-t / decay)
            * np.minimum(1, t / 0.006)
            * np.minimum(1, (4 * decay - t) / 0.05),
        )

    # Six bars. A short chime answers each measured crossing.
    chords = [
        (38, 54, 57, 61, 64),
        (35, 54, 57, 62, 66),
        (31, 50, 54, 59, 62),
        (33, 52, 57, 59, 61),
        (35, 54, 57, 62, 66),
        (38, 54, 57, 59, 64),
    ]
    pulse = np.arange(rate // 2) / rate
    for i, chord in enumerate(chords):
        start = 2 * i
        for j, n in enumerate(chord[1:]):
            mallet(start + 0.024 * j, n, 0.112, 0.66)
            mallet(start + 0.82 + 0.25 * j, n + 12, 0.054, 0.19)
        for onset in [0, 0.76, 1.51]:
            mallet(start + onset, chord[0] + (7 if onset == 1.51 else 0), 0.27, 0.255)
        for onset in [0, 1]:
            kick = np.sin(
                2 * np.pi * (54 * pulse + 2.6 * (1 - np.exp(-30 * pulse)))
            ) * np.exp(-13 * pulse)
            add(start + onset, 0.32 * kick)
        for j in range(8):
            noise = np.diff(rng.normal(size=len(pulse) + 1))
            add(
                start + j * 0.25,
                (0.015 if j % 2 == 0 else 0.035) * noise * np.exp(-pulse * 42),
            )
    for event in metrics["crossings"]:
        if event["measured_s"] is not None:
            pitch = {"left": 76, "right": 81, "up": 83, "down": 74}[event["direction"]]
            mallet(event["measured_s"], pitch, 0.108, 0.21)
    audio[-rate // 4 :] *= np.linspace(1, 0, rate // 4)
    pcm = (np.tanh(audio) * 27000).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, len(pcm), "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())
