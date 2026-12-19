"""Private writing source. Block capitals with jitter, slant and size variation."""

import random

# Path vertices in a 10 x 14 mm cell.
PENMANSHIP = {
    "A": ["0,14 5,0 10,14", "2,9 8,9"],
    "C": ["10,2 8,0 3,0 0,3 0,11 3,14 8,14 10,12"],
    "E": ["10,0 0,0 0,14 10,14", "0,7 8,7"],
    "G": ["10,3 8,0 3,0 0,3 0,11 3,14 8,14 10,12 10,8 6,8"],
    "I": ["1,0 9,0", "5,0 5,14", "1,14 9,14"],
    "N": ["0,14 0,0 10,14 10,0"],
    "O": ["4,0 2,0 0,3 0,11 3,14 7,14 10,11 10,3 8,0 4,0"],
    "R": ["0,14 0,0 7,0 10,2 10,5 7,7 0,7", "5,7 10,14"],
    "T": ["0,0 10,0", "5,0 5,14"],
    "U": ["0,0 0,10 2,14 8,14 10,10 10,0"],
}


def write(words, seed):
    rng = random.Random(seed)
    strokes = []
    for row, word in enumerate(words):
        start = (4 - len(word)) * 10.5 + 4 + rng.uniform(-1, 1)
        slope = rng.uniform(-0.065, 0.115)
        for col, letter in enumerate(word):
            left = start + col * 21 + rng.uniform(-0.7, 0.7)
            top = 1 + row * 25 + rng.uniform(-0.6, 0.6)
            w, h = rng.uniform(0.96, 1.13), rng.uniform(0.94, 1.08)
            for path in PENMANSHIP[letter]:
                stroke = []
                for pair in path.split():
                    x, y = map(float, pair.split(","))
                    stroke.append(
                        [
                            left + x * w + (14 - y) * slope + rng.uniform(-0.2, 0.2),
                            top + y * h + rng.uniform(-0.2, 0.2),
                        ]
                    )
                strokes.append(stroke)
    return strokes
