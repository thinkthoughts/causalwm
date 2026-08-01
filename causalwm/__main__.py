# Licensed under the MIT License.
"""``python -m causalwm`` — the encoder's zero-data CLI.

Dispatches to :func:`causalwm.encoder._cli`, so::

    python -m causalwm                    # end-to-end OHLCV -> channels -> phi demo
    python -m causalwm --list-programs    # browse the 151 discovered programs
    python -m causalwm --show NAME        # print one program's source, verbatim
    python -m causalwm --selftest         # seeded numeric checksum of forward()

``python causalwm/encoder.py`` does the same thing without the package.
"""
from .encoder import _cli

if __name__ == "__main__":
    raise SystemExit(_cli())
