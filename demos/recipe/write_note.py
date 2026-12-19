"""Private end of a live challenge. The only stdout bytes are XYZ samples."""

import argparse
import sys

from author import write
from isolate import encode
from kitchen import BINS
from pen import Pen, pen_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", nargs=3, type=str.upper, choices=sorted(BINS))
    args = parser.parse_args()
    if len(set(args.order)) != 3:
        parser.error("Choose three different ingredients")
    pen = Pen(pen_model(), write(args.order, 41))
    sys.stdout.buffer.write(encode(pen.sense(121)))


if __name__ == "__main__":
    main()
