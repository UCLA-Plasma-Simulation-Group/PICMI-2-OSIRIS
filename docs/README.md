# PICMI-2-OSIRIS

Convert a [PICMI](https://github.com/picmi-standard/picmi) input script into an OSIRIS input deck.

The PICMI script is used unchanged, whatever code it was written for: `from pywarpx import picmi`, `from fbpic import picmi`
and the like are redirected to the converter.

## Contents

| Path | What it is |
|---|---|
| `source/picmi2osiris.py` | The converter. It is also a PICMI implementation that scripts can import |
| `source/examples/lwfa_2d.py` | Example: 2D laser wakefield acceleration with an external bunch |
| `source/examples/picmi_standard/` | The two examples of the PICMI repository, unmodified, with their license |
| `source/tests/` | Test suite. Most tests run OSIRIS and compare its output with the PICMI input |
| `source/osiris-transpose-buffer.patch` | Fix for OSIRIS, needed only for laser pulses along x2 or x3 |
| [`docs/user_guide.md`](user_guide.md) | Options, what becomes what, limits, and how to run the tests |
| [`docs/osiris_issues.md`](osiris_issues.md) | OSIRIS problems found while testing |

## Quick start

Requires Python 3.11 or later.

```bash
pip install "picmistandard>=0.35" numpy h5py
cd source
python picmi2osiris.py examples/lwfa_2d.py -o os-stdin --nodes 4,1
```

This writes the deck `os-stdin`. Its header lists the normalization, the axes, and every decision that the converter made,
tagged `CHOICE`, `CHANGED` or `NOT CONVERTED`. **Read the header before running the deck.**

Then run it in OSIRIS, with as many ranks as `--nodes` asks for:

```bash
mpirun -n 4 /path/to/osiris/bin/osiris-2D.e os-stdin
```

The user guide shows [how to run all three examples](user_guide.md#examples), including the two of the PICMI repository.

## Status

- Written for, and tested with, the open-source OSIRIS (osiris-code/osiris, commit a858fe1).
- 1D, 2D, 3D and axisymmetric r-z decks are tested, quasi-3D will be tested soon.


Please submit your questions and feature requests to Frank Tsung at tsung@physics.ucla.edu.



