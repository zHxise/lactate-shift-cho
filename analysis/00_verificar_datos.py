"""Check that the dataset is present and is the right one (SHA-256).

Run before the other scripts. If the file is another version or was
downloaded incompletely, the results change without warning.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARCHIVO = RAIZ / "data" / "raw" / "1-s2_0-S0098135421000041-mmc3.xlsx"
SHA256 = "d572a1aa4a74bbaecb10046e759364d1740dc8731de86661d7646ad14758e839"


def sha256(path: Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(bloque):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not ARCHIVO.exists():
        print(f"MISSING dataset: {ARCHIVO}")
        print("Instructions to get it: data/raw/README.md")
        return 1
    real = sha256(ARCHIVO)
    if real != SHA256:
        print("The file exists but does NOT match the expected one.")
        print(f"  expected: {SHA256}")
        print(f"  obtained: {real}")
        print("It may be another version of the supplement or an incomplete download.")
        return 1
    print(f"OK: dataset verified ({ARCHIVO.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
