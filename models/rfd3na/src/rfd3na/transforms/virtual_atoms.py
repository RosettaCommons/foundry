"""
Virtual-atom transforms for Atom14
"""

from typing import cast

import biotite.structure as struc
import numpy as np
from atomworks.io.utils.atom_array_plus import insert_atoms
from atomworks.ml.transforms.base import (
    Transform,
)
from atomworks.ml.utils.token import get_token_starts
from rfd3na._core.common import exists
from rfd3na.constants import (
    ATOM14_ATOM_NAMES,
    ATOM23_ATOM_NAME_TO_ELEMENT,
    ATOM23_ATOM_NAMES_DNA,
    ATOM23_ATOM_NAMES_RNA,
    VIRTUAL_ATOM_ELEMENT_NAME,
    association_schemes,
    association_schemes_stripped,
    ccd_ordering_atomchar,
)
from rfd3na.transforms.conditioning_base import (
    UnindexFlaggedTokens,
)
from rfd3na.transforms.util_transforms import (
    assert_single_representative,
    get_af3_token_representative_masks,
)


def map_to_association_scheme(
    atom_names: list | str, res_name: str, scheme="atom14", ATOM_NAMES=None
):
    """
    Maps a list of names to the atom14 naming scheme for that particular name (within a specific residue)
    NB this function is a bit more general since it is used to handle tipatoms too.
    """
    if scheme not in association_schemes_stripped:
        raise ValueError(
            f"Scheme {scheme} not found in association_schemes_stripped. Available schemes: {list(association_schemes_stripped.keys())}"
        )
    atom_names = [atom_names] if isinstance(atom_names, str) else atom_names
    idxs = np.array(
        [
            association_schemes_stripped[scheme][res_name].index(name)
            for name in atom_names
        ]
    )
    if ATOM_NAMES is None:
        return ATOM14_ATOM_NAMES[idxs]
    else:
        return ATOM_NAMES[idxs]


def map_names_to_elements(
    atom_names: list | str, default=VIRTUAL_ATOM_ELEMENT_NAME
) -> np.ndarray:
    """
    Maps ATOM14 atom names to their corresponding elements.
    If a name is not in ATOM14_ATOM_NAMES (e.g. if atom name is VX - virtual atom),
    then it returns the default value
    """
    atom_names = [atom_names] if isinstance(atom_names, str) else atom_names
    elements = [ATOM23_ATOM_NAME_TO_ELEMENT.get(name, default) for name in atom_names]
    return np.array(elements)


def generate_atom_mappings_(scheme="atom14"):
    scheme = association_schemes[scheme]

    atom_mapping = {}
    symmetry_mapping = {}

    for aaa, atom_names in ccd_ordering_atomchar.items():
        if aaa not in scheme:
            continue

        mapping = list(range(len(atom_names)))
        scheme_names = scheme[aaa]

        for ccd_index in range(len(atom_names)):
            atom_name = atom_names[ccd_index]
            if atom_name is not None:
                assert (
                    atom_name in scheme_names
                ), f"{atom_name} not in CCD ordering for {aaa}"
                scheme_index = scheme_names.index(atom_name)
                scheme_index_in_cur_mapping = mapping.index(scheme_index)
                mapping[ccd_index], mapping[scheme_index_in_cur_mapping] = (
                    mapping[scheme_index_in_cur_mapping],
                    mapping[ccd_index],
                )

        assert set(mapping) == set(range(len(scheme_names)))

        # atom_mapping[aaa] = mapping
        atom_mapping[aaa] = mapping

        ##################################################################
        # Temporarily comment this out
        # if aaa in symmetric_atomchar:
        #     symmetry_mapping[aaa] = []
        #     for group in symmetric_atomchar[aaa]:
        #         indices = [atom14_names.index(name) for name in group]
        #         symmetry_mapping[aaa].append(indices)
        symmetry_mapping = {}
        ##################################################################

    # Test that the mapping is valid
    for aaa in atom_mapping.keys():
        idxs = atom_mapping[aaa]

        assert len(idxs) == len(set(idxs)), f"Duplicate indices in mapping for {aaa}"

        atom_mapping_expected = np.array(scheme[aaa])[idxs]
        atom_mapping_actual = np.array(ccd_ordering_atomchar[aaa])

        assert np.array_equal(
            atom_mapping_expected, atom_mapping_actual
        ), f"Mapping mismatch for {aaa}: {atom_mapping_expected} != {atom_mapping_actual}"

    return atom_mapping, symmetry_mapping


def permute_symmetric_atom_names_(
    atom_names: np.ndarray, res_name: str, association_map: dict, symmetry_map: dict
) -> np.ndarray:
    # NB: Can leak GT sequence if the model receives the canconical ordering of atoms as input
    # With the structure-local atom attention it will not unless N_keys(n_attn_seq_neighbours) > n_atom_attn_queries.

    if res_name in association_map:
        idx_to_swap = association_map[res_name]
        atom_names = atom_names[idx_to_swap]
        if res_name in symmetry_map:
            for group in symmetry_map[res_name]:
                if np.random.rand() < 0.5:  # random swap
                    atom_names[group] = atom_names[group[::-1]]
    return atom_names


#####################################################################################################
# Virtual atom transforms
#####################################################################################################


class PadTokensWithVirtualAtoms(Transform):
    """
    Pads tokens with virtual atoms to ensure all residue tokens have a fixed number of atoms

    Applies padding only to the tokens who do not have sequence
    Applies association schema during training and to tokens with sequence.
    """

    requires_previous_transforms = [UnindexFlaggedTokens]  # type: ignore[list-item]

    def __init__(
        self,
        n_atoms_per_token,
        atom_to_pad_from,
        association_scheme,
    ):
        self.n_atoms_per_token = n_atoms_per_token
        self.atom_to_pad_from = atom_to_pad_from
        self.association_scheme = association_scheme
        if exists(association_scheme):
            self.association_map_, self.symmetry_map_ = generate_atom_mappings_(
                association_scheme
            )

    def forward(self, data: dict) -> dict:
        atom_array = data["atom_array"]
        starts = get_token_starts(atom_array, add_exclusive_stop=True)
        token_starts = starts[:-1]
        token_level_array = atom_array[token_starts]
        is_motif_atom_with_fixed_seq = token_level_array.is_motif_atom_with_fixed_seq
        is_motif_token_unindexed = token_level_array.is_motif_atom_unindexed

        token_ids = np.unique(atom_array.token_id)
        assert len(token_ids) == len(
            is_motif_atom_with_fixed_seq
        ), "Token ids and token level array have different lengths!"

        # Unindexed tokens are never fully atomized, but may be assigned as atomized to have repr atoms:
        if self.association_scheme == "atom23":
            is_residue = (
                token_level_array.is_protein & ~token_level_array.atomize
            ) | is_motif_token_unindexed

            is_residue_NA = (
                (token_level_array.is_dna | token_level_array.is_rna)
                & ~token_level_array.atomize
            ) | is_motif_token_unindexed

            # Unindexed tokens are never padded, and so are treated as residues with fixed sequence.
            is_paddable = (is_residue_NA | is_residue) & ~(
                is_motif_atom_with_fixed_seq | is_motif_token_unindexed
            )
            is_non_paddable_residue = (is_residue_NA | is_residue) & (
                is_motif_atom_with_fixed_seq | is_motif_token_unindexed
            )
        else:
            is_residue = (
                token_level_array.is_protein & ~token_level_array.atomize
            ) | is_motif_token_unindexed

            # Unindexed tokens are never padded, and so are treated as residues with fixed sequence.
            is_paddable = is_residue & ~(
                is_motif_atom_with_fixed_seq | is_motif_token_unindexed
            )
            is_non_paddable_residue = is_residue & (
                is_motif_atom_with_fixed_seq | is_motif_token_unindexed
            )
        # Collect virtual atoms to insert (we will insert them all at once)
        virtual_atoms_to_insert = []
        insert_positions = []

        # First pass: collect virtual atoms for insertion
        for token_id, (start, end) in enumerate(zip(starts[:-1], starts[1:])):
            if is_paddable[token_id]:
                token = atom_array[start:end]

                # First, pad with virtual atoms if needed
                if self.association_scheme == "atom23" and atom_array[start].is_dna:
                    n_atoms_per_token = 22
                    central_atom = "C1'"
                elif self.association_scheme == "atom23" and atom_array[start].is_rna:
                    n_atoms_per_token = 23
                    central_atom = "C1'"
                else:
                    n_atoms_per_token = self.n_atoms_per_token
                    central_atom = self.atom_to_pad_from

                n_pad = n_atoms_per_token - len(token)

                if n_pad > 0:
                    mask = get_af3_token_representative_masks(
                        token, central_atom=central_atom
                    )

                    assert_single_representative(token, central_atom=central_atom)

                    # ... Create virtual atoms
                    pad_atoms = token[mask].copy()
                    pad_atoms = (
                        pad_atoms[0]
                        if isinstance(pad_atoms, struc.AtomArray)
                        else pad_atoms
                    )
                    pad_atoms.element = VIRTUAL_ATOM_ELEMENT_NAME

                    # ... Expand to desired number of atoms
                    pad_array = struc.array([pad_atoms] * n_pad)

                    # ... Change occupancy | if any atom in the token has occupancy, set to 1.0
                    occ = 1.0 if pad_atoms.occupancy.sum() > 0.0 else 0.0
                    pad_array.occupancy = np.full(n_pad, occ)

                    # ... Even if the input pad_atoms are all motif, we don't ever want padded atoms to be motif
                    # (only if the annotation exists: assigning `pad_array.is_motif_atom`
                    # when it does not set a plain attribute that is discarded)
                    if "is_motif_atom" in pad_array.get_annotation_categories():
                        pad_array.set_annotation(
                            "is_motif_atom", np.zeros(n_pad, dtype=bool)
                        )

                    # ... Pad_atoms should never inherit fixed state
                    if data["is_inference"]:
                        pad_array.set_annotation(
                            "is_motif_atom_with_fixed_coord",
                            np.zeros(
                                n_pad, dtype=token.is_motif_atom_with_fixed_coord.dtype
                            ),
                        )

                    # Handle multidimensional annotations
                    def _fix_multidimensional_annotations_in_pad_array(
                        atomarray, padarray
                    ):
                        for annotation in atomarray.get_annotation_categories():
                            if len(atomarray.get_annotation(annotation).shape) > 1:
                                stacked = np.stack(
                                    padarray.get_annotation(annotation)
                                ).astype(float)
                                padarray.del_annotation(annotation)
                                padarray.set_annotation(annotation, stacked)
                        return padarray

                    pad_array = _fix_multidimensional_annotations_in_pad_array(
                        token, pad_array
                    )

                    # Collect virtual atoms for later insertion
                    virtual_atoms_to_insert.append(pad_array)
                    insert_positions.append(end)

        # Insert all virtual atoms at once using insert_atoms
        if virtual_atoms_to_insert:
            atom_array_padded = insert_atoms(
                atom_array, virtual_atoms_to_insert, insert_positions
            )
        else:
            atom_array_padded = atom_array

        # Initialize gt_atom_name annotation if it doesn't exist
        if "gt_atom_name" not in atom_array_padded.get_annotation_categories():
            atom_array_padded.set_annotation(
                "gt_atom_name", np.empty(len(atom_array_padded), dtype="U4")
            )

        # This is a one-body annotation; AW3 also types two-body accessors here.
        gt_atom_names = cast(
            np.ndarray, atom_array_padded.get_annotation("gt_atom_name")
        )

        # Second pass: process tokens with proper atom name assignment after padding
        # Get updated token starts after padding
        starts_padded = get_token_starts(atom_array_padded, add_exclusive_stop=True)

        for token_id, (start, end) in enumerate(
            zip(starts_padded[:-1], starts_padded[1:])
        ):
            if atom_array_padded[start].is_dna:
                ATOM_NAMES = ATOM23_ATOM_NAMES_DNA
            elif atom_array_padded[start].is_rna:
                ATOM_NAMES = ATOM23_ATOM_NAMES_RNA
            else:
                ATOM_NAMES = ATOM14_ATOM_NAMES

            if is_paddable[token_id]:
                # ... Permutation of atom names during training
                if not data["is_inference"] and exists(self.association_scheme):
                    atom_names = permute_symmetric_atom_names_(
                        ATOM_NAMES,
                        atom_array_padded.res_name[start],
                        association_map=self.association_map_,
                        symmetry_map=self.symmetry_map_,
                    )
                else:
                    atom_names = ATOM_NAMES

                atom_array_padded.atom_name[start:end] = atom_names
                gt_atom_names[start:end] = atom_names

            elif is_non_paddable_residue[token_id]:
                # When sequence-constrained, we want to directly map the residue name based on the sequence
                atom_names, res_name = (
                    atom_array_padded.atom_name[start:end],
                    atom_array_padded.res_name[start],
                )
                gt_atom_names[start:end] = atom_names
                atom_names = map_to_association_scheme(
                    atom_names,
                    res_name,
                    scheme=self.association_scheme,
                    ATOM_NAMES=ATOM_NAMES,
                )
                atom_array_padded.atom_name[start:end] = atom_names
            else:
                # ... Add gt_atom_name annotation to other tokens
                atom_names = atom_array_padded.atom_name[start:end]
                gt_atom_names[start:end] = atom_names

            # ... Update atom array
            assert {VIRTUAL_ATOM_ELEMENT_NAME} != set(
                atom_array_padded.element[start:end].tolist()
            ), (
                "Padded atoms should be virtual atoms, but found: "
                f"{set(atom_array_padded.element[start:end].tolist())}"
            )

        data["atom_array"] = atom_array_padded
        return data
