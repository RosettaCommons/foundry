"""to_device must move tensors without recursing into Biotite atom arrays."""

from collections import namedtuple

import numpy as np
import torch
from biotite.structure import AtomArray, stack
from rfd3na._core.utils.device import to_device

Pair = namedtuple("Pair", "tensor label")


class _Movable:
    def __init__(self):
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


def test_moves_tensors_and_keeps_atom_arrays_whole():
    atoms = AtomArray(3)
    atoms.coord = np.zeros((3, 3), dtype=np.float32)
    movable = _Movable()
    data = {
        "tensor": torch.zeros(2),
        "movable": movable,
        "atom_array": atoms,
        "atom_stack": stack([atoms, atoms]),
        "nested": {"list": [movable, atoms], "pair": Pair(movable, "A")},
        "string": "A",
        "number": 3,
        "none": None,
    }

    out = to_device(data, "meta")

    assert out["tensor"].device.type == "meta"
    assert movable.moved_to == "meta"
    assert out["atom_array"] is atoms
    assert out["atom_stack"] is data["atom_stack"]
    assert out["nested"]["list"][1] is atoms
    assert isinstance(out["nested"]["pair"], Pair)
    assert out["nested"]["pair"].label == "A"
    assert (out["string"], out["number"], out["none"]) == ("A", 3, None)
