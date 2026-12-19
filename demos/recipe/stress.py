"""Single bounded sweep. Try every distinct three-layer order, including non-recipes."""

from collections import Counter
from itertools import permutations

import author
import isolate
from demo import CASES, HERE
from kitchen import BINS, Cook, kitchen
from pen import Pen, pen_model
from solve_note import save


def main():
    pen, scene = pen_model(), kitchen()
    tally = Counter()
    rows = []
    for i, order in enumerate(permutations(BINS, 3)):
        words = list(order)
        source = Pen(pen, author.write(words, 1000 + i))
        row = {"intended": words, "writer": 1000 + i, "sensor": 4000 + i}
        for noise in (0.12, 0.30, 0.60):
            read, proof = isolate.run(isolate.encode(source.sense(4000 + i, noise)))
            if proof["worker_sha256"] != CASES["worker_sha256"]:
                raise RuntimeError("decoder changed")
            status = (
                "exact"
                if read.get("words") == words
                else ("reject" if "error" in read else "wrong")
            )
            tally[f"{noise:.2f} mm {status}"] += 1
            row[str(noise)] = read.get("words", read.get("error"))
        # Explicitly separate this actuator test from recognition.
        execution = Cook(scene).execute(words)
        tally["prop pass" if execution["pass"] else "prop fail"] += 1
        row["execution"] = execution
        rows.append(row)
    save(HERE / "artifacts/stress.json", {"summary": dict(tally), "cases": rows}, True)
    print(tally)


if __name__ == "__main__":
    main()
