"""Runs generated decks with OSIRIS. Set OSIRIS_BIN to the folder with osiris-1D.e, osiris-2D.e and osiris-3D.e, and OSIRIS_BIN_PATCHED to
the same with osiris-transpose-buffer.patch applied (for pulses with direction > 1)."""
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from picmi2osiris import Converter, _steps_taken, constants as cst, picmi

BIN = os.environ.get("OSIRIS_BIN")
BIN_PATCHED = os.environ.get("OSIRIS_BIN_PATCHED")


class Result:
    """Output of a run; positions in m along the OSIRIS axes"""
    def __init__(self, folder, converter, log):
        self.folder, self.conv, self.log = folder, converter, log

    def grid(self, path, name, index):
        import h5py
        with h5py.File(f"{self.folder}/MS/{path}/{name}-{index:06d}.h5") as f:
            data = np.array(f[[k for k in f if k != "AXIS" and isinstance(f[k], h5py.Dataset)][0]], dtype=float).T
            limits = [np.array(f[f"AXIS/{k}"]) for k in sorted(f["AXIS"])]
            time = float(f.attrs["TIME"][0]) / self.conv.wp
            dataset = [k for k in f if k != "AXIS" and isinstance(f[k], h5py.Dataset)][0]
            shift = np.array({**f.attrs, **f[dataset].attrs}["OFFSET_X"], dtype=float)
        x = []
        for i, (lo, hi) in enumerate(limits):
            d = (hi - lo) / data.shape[i]
            x.append((lo + d * (np.arange(data.shape[i]) + shift[i])) * self.conv.L)
        return data, x, time

    def field(self, name, index):
        data, x, time = self.grid(f"FLD/{name}", name, index)
        return data * (self.conv.B0 if name[0] == "b" else self.conv.E0), x, time

    def charge(self, species, index=0):
        """Charge density [C/m^3]"""
        data, x, time = self.grid(f"DENSITY/{species}/charge", f"charge-{species}", index)
        return data * self.conv.n0 * 1e6 * cst.q_e, x, time

    def raw(self, species, index=0):
        import h5py
        with h5py.File(f"{self.folder}/MS/RAW/{species}/RAW-{species}-{index:06d}.h5") as f:
            return {k: np.array(f[k]) for k in ("x1", "x2", "x3", "p1", "p2", "p3", "q", "ene") if k in f}


@pytest.fixture
def osiris(tmp_path):
    if not BIN:
        pytest.skip("set OSIRIS_BIN to run OSIRIS")
    count = [0]

    def run(sim, ranks=1, **options):
        count[0] += 1
        folder = tmp_path / f"run{count[0]}"
        folder.mkdir()
        conv = Converter(sim, file_name="os-stdin", **options)
        deck = conv.convert()
        deck.write(folder / "os-stdin")
        transposed = any(s.name == "zpulse" and s.entries["direction"] > 1 for s in deck.sections)
        if transposed and not BIN_PATCHED:
            pytest.skip("set OSIRIS_BIN_PATCHED for pulses along x2 or x3")
        command = [f"{BIN_PATCHED if transposed else BIN}/osiris-{conv.ndim}D.e", "os-stdin"]
        if ranks > 1:
            command = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-n", str(ranks)] + command
        out = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=600)
        log = out.stdout + out.stderr
        assert "Osiris run completed normally" in log or "run completed" in log.lower(), log[-3000:] + str(deck)[-1500:]
        result = Result(folder, conv, log)
        result.deck = deck
        return result
    yield run
    _steps_taken.clear()


__all__ = ["picmi"]
