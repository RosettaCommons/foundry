"""Write CIF/BCIF files with the options and defaults of AtomWorks 3.0's ``to_cif_file``.

AtomWorks 3.1 moved the writer's keyword options (``include_entity_poly``,
``extra_fields``, ``extra_categories``, ``id``) into a ``CIFWriteConfig`` and
changed what happens when they are omitted: a call without a config now writes
every custom annotation and unrounded coordinates, while a hand-built config
names the data block ``"unknown_id"`` and omits entity categories. This helper
keeps the 3.0 output: data block named after the file, entity categories
written, no extra annotations unless asked for, and coordinates rounded to
3 decimals (done by Biotite 1 on write; Biotite 2 needs ``coord_decimals=3``).
Checked against AtomWorks 3.0.4: same categories, columns and values; only the
column order within ``_atom_site`` differs, which comes from Biotite 2.
"""

import os
from collections.abc import Sequence
from typing import Literal

from atomworks.io.utils.io_utils import (
    CIFFileType,
    CIFWriteConfig,
    atom_array_to_file,
)
from biotite.structure import AtomArray, AtomArrayStack


def write_cif(
    structure: AtomArray | AtomArrayStack | list[AtomArray],
    path: str | os.PathLike,
    *,
    file_type: CIFFileType | None = None,
    id: str | None = None,
    include_entity_categories: bool = True,
    extra_fields: Sequence[str] | Literal["all"] = (),
    extra_categories: dict | None = None,
) -> str:
    """Write ``structure`` to ``path`` as CIF/BCIF and return the written path.

    Args:
        structure: The structure to write; a list or stack writes one model each.
        path: Output path. The suffix for ``file_type`` is appended if missing.
        file_type: ``cif`` or ``bcif``, optionally with ``.gz``/``.gzip``/``.zst``.
            Inferred from ``path`` if None.
        id: Data block name. Defaults to the file name, as in AtomWorks 3.0.
        include_entity_categories: Write ``_entity``, ``_entity_poly`` etc.
            Replaces AtomWorks 3.0's ``include_entity_poly``.
        extra_fields: Additional annotations to write, or ``"all"``. None are
            written by default.
        extra_categories: Additional CIF categories, ``{category: {column: value}}``.
    """
    config = CIFWriteConfig(
        id=id or os.path.basename(os.path.abspath(path)),
        include_entity_categories=include_entity_categories,
        extra_fields="all" if extra_fields == "all" else list(extra_fields),
        extra_categories=extra_categories,
        coord_decimals=3,
    )
    written = atom_array_to_file(structure, path, file_type=file_type, config=config)
    assert isinstance(written, str)
    return written
