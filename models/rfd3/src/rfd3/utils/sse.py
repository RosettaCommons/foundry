import biotite.structure as struc
import numpy as np


def annotate_sse_symbols(atom_array: struc.AtomArray) -> np.ndarray:
    """Return P-SEA symbols on both Biotite 1 (letters) and 2 (integer codes)."""
    sse: np.ndarray = struc.annotate_sse(atom_array)
    if hasattr(struc, "PSeaElement"):
        return struc.PSeaElement.to_symbols(sse)
    return sse
