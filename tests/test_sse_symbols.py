"""Secondary structure labels should agree across Biotite versions."""

import importlib

import biotite.structure as struc
import numpy as np
import pytest


@pytest.fixture
def trace():
    """Synthetic alpha-carbon trace followed by a non-peptide residue."""
    i = np.arange(12)
    angle = np.deg2rad(100 * i)
    helix = np.column_stack((2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * i))
    j = np.arange(10)
    strand = np.column_stack((40 + 3.3 * j, 0.9 * (-1) ** j, np.full(10, 30)))
    coords = np.vstack((helix, strand, [100, 0, 0]))
    n = len(coords)
    atoms = struc.AtomArray(n)
    atoms.coord = coords.astype(np.float32)
    atoms.atom_name = np.array(["CA"] * (n - 1) + ["C1"])
    atoms.res_name = np.array(["ALA"] * (n - 1) + ["LIG"])
    atoms.res_id = np.arange(1, n + 1)
    atoms.element = np.full(n, "C")
    atoms.set_annotation("token_id", np.arange(n))
    atoms.set_annotation("chain_iid", np.full(n, "A_1"))
    return atoms


@pytest.mark.parametrize("model", ["rfd3", "rfd3na"])
def test_secondary_structure_fractions(model, trace):
    metrics = importlib.import_module(f"{model}.metrics.metrics_utils")
    result = metrics.get_ss_metrics_and_rg(trace)
    fractions = [
        result[key] for key in ("helix_fraction", "sheet_fraction", "loop_fraction")
    ]
    assert all(value > 0 for value in fractions)
    assert sum(fractions) == pytest.approx(1.0)


@pytest.mark.parametrize("model", ["rfd3", "rfd3na"])
def test_secondary_structure_types(model, trace):
    transforms = importlib.import_module(f"{model}.transforms.ppi_transforms")
    types = transforms.get_secondary_structure_types(trace)
    assert (types[:-1].sum(axis=1) == 1).all()
    assert types[5, 0] and types[16, 1] and types[0, 2]
    assert not types[-1].any()
