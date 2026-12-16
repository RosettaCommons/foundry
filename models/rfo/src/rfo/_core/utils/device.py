"""Move nested pipeline outputs between devices."""

from typing import Any

import tree
from biotite.structure import AtomArray, AtomArrayStack


def to_device(structure: Any, device: Any) -> Any:
    """Move every tensor in a nested structure to ``device``.

    Anything with a ``.to`` method is moved; other leaves are returned unchanged.
    ``AtomArray`` and ``AtomArrayStack`` are kept whole. Since Biotite 1.7 they
    register as ``collections.abc.Sequence``, so ``tree.map_structure`` would
    recurse into them atom by atom and then fail to rebuild them.
    """

    def _move(x: Any) -> Any:
        if isinstance(x, AtomArray | AtomArrayStack):
            return x
        if hasattr(x, "to"):
            return x.to(device)
        return None  # keep descending; unchanged leaves are kept as-is

    return tree.traverse(_move, structure, top_down=True)
