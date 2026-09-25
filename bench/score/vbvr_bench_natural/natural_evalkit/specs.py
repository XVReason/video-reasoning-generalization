"""Per-family criteria, copied from the VBVR-EvalKit and mapped onto natural components.

Every family keeps the EvalKit's criterion names and weights (its
``TASK_WEIGHTS`` / ``DEFAULT_WEIGHTS`` table, EvalKit commit ``275472f``). Each
criterion is assigned to one of four natural-domain components:

* ``F`` final state: the answer as it stands in the last frame
  (identification, position, marking, completion, count, angle, ...);
* ``P`` process: how the answer was reached (movement, sequence, animation,
  smoothness, timing, legality of moves);
* ``V`` preservation: everything the task must leave alone (fidelity,
  preservation, layout, structure, visual quality);
* ``X`` no extras: nothing else may be marked, added or moved
  (uniqueness, no wrong connections, no new shapes).

The assignment is data, not code, so it can be reviewed criterion by
criterion. Route families (G-13, G-16, G-18, O-39) put their path-optimality
and path-validity criteria under ``P``: the EvalKit measures them on the
tracked agent's path (length ratio, wall avoidance), which is the process, not
the end state. Summing the weights per component gives the family's natural
weighting, which is what :func:`family_weights` returns.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

Criterion = Tuple[str, float, str]

FAMILY_SPECS: Dict[str, List[Criterion]] = {
    "G-3": [
        ("classification", 0.3, "F"),
        ("order", 0.3, "F"),
        ("fidelity", 0.3, "V"),
        ("layout", 0.1, "F"),
    ],
    "G-5": [
        ("color_matching", 0.3, "F"),
        ("alignment", 0.25, "F"),
        ("path", 0.2, "P"),
        ("fidelity", 0.15, "V"),
        ("star_invariance", 0.1, "V"),
    ],
    "G-8": [
        ("tracking", 0.1, "P"),
        ("horizontal", 0.1, "P"),
        ("alignment", 0.6, "F"),
        ("identification", 0.1, "F"),
        ("fidelity", 0.1, "V"),
    ],
    "G-9": [
        ("region", 0.3, "F"),
        ("shape", 0.3, "F"),
        ("completeness", 0.25, "F"),
        ("border_quality", 0.15, "V"),
    ],
    "G-13": [
        ("sequence", 0.35, "P"),
        ("path_optimal", 0.35, "P"),
        ("movement", 0.2, "P"),
        ("completeness", 0.1, "F"),
    ],
    "G-15": [
        ("completion", 0.45, "F"),
        ("grid_preserved", 0.3, "V"),
        ("avoidance", 0.15, "P"),
        ("movement", 0.1, "P"),
    ],
    "G-16": [
        ("block_visit", 0.4, "P"),
        ("path_optimal", 0.3, "P"),
        ("completion", 0.2, "F"),
        ("movement", 0.1, "P"),
    ],
    "G-18": [
        ("path_optimal", 0.5, "P"),
        ("completion", 0.25, "F"),
        ("movement", 0.15, "P"),
        ("fidelity", 0.1, "V"),
    ],
    "G-21": [
        ("occlusion", 0.35, "F"),
        ("permanence", 0.3, "F"),
        ("motion", 0.2, "P"),
        ("consistency", 0.15, "V"),
    ],
    "G-24": [
        ("alignment", 0.35, "F"),
        ("no_rotation", 0.3, "F"),
        ("movement", 0.2, "P"),
        ("fidelity", 0.15, "V"),
    ],
    "G-25": [
        ("rotation", 0.4, "F"),
        ("alignment", 0.3, "F"),
        ("order", 0.2, "P"),
        ("fidelity", 0.1, "V"),
    ],
    "G-29": [
        ("extreme_id", 0.4, "F"),
        ("marking", 0.35, "F"),
        ("visual", 0.15, "V"),
        ("fidelity", 0.1, "V"),
    ],
    "G-31": [
        ("completion", 0.35, "F"),
        ("circles_preserved", 0.5, "V"),
        ("path_quality", 0.15, "P"),
    ],
    "G-39": [
        ("objects_preserved", 0.45, "V"),
        ("green_box_shifted", 0.4, "F"),
        ("box_fidelity", 0.15, "V"),
    ],
    "G-41": [("completion", 0.45, "F"), ("grid_preserved", 0.35, "V"), ("movement", 0.2, "P")],
    "G-43": [
        ("room_id", 0.5, "F"),
        ("marking", 0.3, "F"),
        ("visual", 0.15, "V"),
        ("fidelity", 0.05, "V"),
    ],
    "G-45": [
        ("agent_movement", 0.3, "P"),
        ("key_collected", 0.35, "F"),
        ("door_reached", 0.25, "F"),
        ("sequence", 0.1, "P"),
    ],
    "G-47": [
        ("key_collection", 0.3, "F"),
        ("order_optimization", 0.25, "P"),
        ("path_efficiency", 0.25, "P"),
        ("movement_legality", 0.2, "P"),
    ],
    "G-51": [
        ("pattern", 0.5, "F"),
        ("color", 0.3, "F"),
        ("visual", 0.15, "V"),
        ("understanding", 0.05, "F"),
    ],
    "G-54": [
        ("object_preservation", 0.2, "V"),
        ("correct_connections", 0.5, "F"),
        ("no_wrong_connections", 0.3, "X"),
    ],
    "G-131": [
        ("pattern", 0.4, "F"),
        ("shape_type", 0.3, "F"),
        ("selection", 0.2, "F"),
        ("annotation", 0.1, "F"),
    ],
    "G-134": [
        ("pattern", 0.4, "F"),
        ("shape_type", 0.3, "F"),
        ("size", 0.2, "F"),
        ("annotation", 0.1, "F"),
    ],
    "G-135": [
        ("pattern_recognition", 0.4, "F"),
        ("selection_correctness", 0.35, "F"),
        ("marking_accuracy", 0.15, "F"),
        ("animation_quality", 0.1, "P"),
    ],
    "G-136": [
        ("overlap_identification", 0.3, "F"),
        ("point_containment", 0.35, "F"),
        ("marking_completeness", 0.2, "F"),
        ("marking_accuracy", 0.15, "F"),
    ],
    "G-138": [
        ("uniqueness", 0.5, "F"),
        ("localization", 0.3, "F"),
        ("annotation", 0.15, "F"),
        ("understanding", 0.05, "F"),
    ],
    "G-140": [
        ("z_order_identification", 0.45, "F"),
        ("outline_accuracy", 0.3, "F"),
        ("marking_uniqueness", 0.15, "X"),
        ("visual_clarity", 0.1, "V"),
    ],
    "G-147": [
        ("shape_recognition", 0.4, "F"),
        ("marking_precision", 0.35, "F"),
        ("marking_quality", 0.15, "V"),
        ("scene_preservation", 0.1, "V"),
    ],
    "G-158": [
        ("identification", 0.4, "F"),
        ("completeness", 0.3, "F"),
        ("position", 0.2, "F"),
        ("annotation", 0.1, "F"),
    ],
    "G-160": [
        ("numerical_identification", 0.4, "F"),
        ("circle_position", 0.3, "F"),
        ("circle_style", 0.2, "V"),
        ("animation_quality", 0.1, "P"),
    ],
    "G-161": [
        ("size_recognition", 0.4, "F"),
        ("marking_precision", 0.35, "F"),
        ("marking_quality", 0.15, "V"),
        ("scene_preservation", 0.1, "V"),
    ],
    "G-167": [
        ("longest_side_identification", 0.5, "F"),
        ("marking_position", 0.25, "F"),
        ("marking_uniqueness", 0.15, "X"),
        ("visual_quality", 0.1, "V"),
    ],
    "G-168": [
        ("aspect_ratio", 0.5, "F"),
        ("uniqueness", 0.2, "X"),
        ("position", 0.2, "F"),
        ("annotation", 0.1, "F"),
    ],
    "G-169": [
        ("calculation", 0.6, "F"),
        ("position", 0.25, "F"),
        ("annotation", 0.1, "F"),
        ("uniqueness", 0.05, "X"),
    ],
    "G-174": [
        ("sorting_correctness", 0.4, "F"),
        ("layout_accuracy", 0.3, "F"),
        ("object_fidelity", 0.2, "V"),
        ("completeness", 0.1, "F"),
    ],
    "G-189": [
        ("midpoint", 0.4, "F"),
        ("position", 0.3, "F"),
        ("range", 0.2, "F"),
        ("visual", 0.1, "V"),
    ],
    "G-193": [
        ("pattern_recognition", 0.3, "F"),
        ("figure_drawing", 0.35, "F"),
        ("label_accuracy", 0.25, "F"),
        ("animation_quality", 0.1, "P"),
    ],
    "G-194": [
        ("center", 0.35, "F"),
        ("fidelity", 0.35, "V"),
        ("structure", 0.2, "F"),
        ("smoothness", 0.1, "P"),
    ],
    "G-202": [
        ("peak_identification", 0.4, "F"),
        ("marking_position", 0.3, "F"),
        ("marking_style", 0.2, "V"),
        ("animation_quality", 0.1, "P"),
    ],
    "G-206": [
        ("edge_count", 0.4, "F"),
        ("marking", 0.35, "F"),
        ("quality", 0.15, "V"),
        ("fidelity", 0.1, "V"),
    ],
    "G-212": [
        ("arrow_identification", 0.5, "F"),
        ("marking_standardization", 0.3, "V"),
        ("marking_precision", 0.15, "F"),
        ("element_preservation", 0.05, "V"),
    ],
    "G-217": [
        ("center_identification", 0.5, "F"),
        ("marking_accuracy", 0.3, "F"),
        ("marking_appearance", 0.15, "V"),
        ("scene_preservation", 0.05, "V"),
    ],
    "G-218": [
        ("angle_recognition", 0.4, "F"),
        ("marking_position", 0.35, "F"),
        ("marking_specification", 0.15, "V"),
        ("triangle_preservation", 0.1, "V"),
    ],
    "G-219": [
        ("position_identification", 0.45, "F"),
        ("marking_precision", 0.3, "F"),
        ("marking_quality", 0.15, "V"),
        ("scene_preservation", 0.1, "V"),
    ],
    "G-221": [
        ("concentric_structure", 0.4, "F"),
        ("color_preservation", 0.35, "V"),
        ("outline_addition", 0.2, "F"),
        ("element_preservation", 0.05, "V"),
    ],
    "G-222": [
        ("pair_id", 0.4, "F"),
        ("calculation", 0.4, "F"),
        ("position", 0.15, "F"),
        ("annotation", 0.05, "F"),
    ],
    "G-223": [
        ("identification", 0.4, "F"),
        ("completeness", 0.3, "F"),
        ("position", 0.2, "F"),
        ("annotation", 0.1, "F"),
    ],
    "G-240": [
        ("border_identification", 0.4, "F"),
        ("border_addition", 0.35, "F"),
        ("border_appearance", 0.15, "V"),
        ("scene_preservation", 0.1, "V"),
    ],
    "G-247": [
        ("character_recognition", 0.45, "F"),
        ("marking_target", 0.3, "F"),
        ("marking_position", 0.15, "F"),
        ("marking_specification", 0.1, "V"),
    ],
    "G-248": [
        ("symmetry_identification", 0.45, "F"),
        ("marking_precision", 0.3, "F"),
        ("marking_quality", 0.15, "V"),
        ("scene_preservation", 0.1, "V"),
    ],
    "G-250": [
        ("triple_intersection_identification", 0.4, "F"),
        ("fill_coverage", 0.3, "F"),
        ("fill_precision", 0.2, "F"),
        ("visual_quality", 0.1, "V"),
    ],
    "G-273": [
        ("physics_reasoning", 0.45, "F"),
        ("marking_correctness", 0.3, "F"),
        ("marking_standardization", 0.2, "V"),
        ("element_preservation", 0.05, "V"),
    ],
    "O-2": [
        ("mixing_correctness", 0.6, "F"),
        ("fill_accuracy", 0.25, "F"),
        ("scene_preservation", 0.1, "V"),
        ("visual_quality", 0.05, "V"),
    ],
    "O-5": [
        ("deletion_accuracy", 0.4, "F"),
        ("symbol_preservation", 0.35, "V"),
        ("order_preservation", 0.15, "V"),
        ("layout_alignment", 0.1, "F"),
    ],
    "O-6": [
        ("rotation_center", 0.3, "F"),
        ("rotation_angle", 0.35, "F"),
        ("position_alignment", 0.25, "F"),
        ("shape_fidelity", 0.1, "V"),
    ],
    "O-9": [
        ("element_preservation", 0.4, "V"),
        ("scaling_ratio", 0.35, "F"),
        ("shape_type_matching", 0.2, "F"),
        ("position_correctness", 0.05, "F"),
    ],
    "O-10": [
        ("first_row_preserved", 0.45, "V"),
        ("bottom_right_correct", 0.35, "F"),
        ("shape_preserved", 0.2, "V"),
    ],
    "O-11": [
        ("first_row_preservation", 0.4, "V"),
        ("second_row_completion", 0.35, "F"),
        ("color_accuracy", 0.2, "F"),
        ("shape_count", 0.05, "X"),
    ],
    "O-12": [
        ("two_step_rule", 0.3, "P"),
        ("first_step", 0.25, "F"),
        ("second_step", 0.25, "F"),
        ("sequence", 0.2, "P"),
    ],
    "O-13": [
        ("two_step_rule", 0.3, "P"),
        ("first_step", 0.25, "F"),
        ("second_step", 0.25, "F"),
        ("sequence", 0.2, "P"),
    ],
    "O-14": [
        ("two_step_rule", 0.3, "P"),
        ("first_step", 0.25, "F"),
        ("second_step", 0.25, "F"),
        ("sequence", 0.2, "P"),
    ],
    "O-15": [
        ("bounce_count", 0.3, "P"),
        ("physics", 0.35, "F"),
        ("trajectory", 0.25, "P"),
        ("smoothness", 0.1, "P"),
    ],
    "O-16": [
        ("mixing", 0.4, "F"),
        ("movement", 0.3, "P"),
        ("overlap", 0.2, "F"),
        ("fidelity", 0.1, "V"),
    ],
    "O-18": [
        ("snells_law", 0.5, "F"),
        ("ray_direction", 0.3, "F"),
        ("ray_completeness", 0.15, "F"),
        ("scene_fidelity", 0.05, "V"),
    ],
    "O-19": [
        ("reflection_angle", 0.4, "F"),
        ("symmetry", 0.3, "F"),
        ("ray_extension", 0.2, "F"),
        ("starting_point", 0.1, "F"),
    ],
    "O-21": [
        ("piece_selection", 0.4, "F"),
        ("shape_matching", 0.3, "F"),
        ("placement", 0.2, "F"),
        ("integrity", 0.1, "V"),
    ],
    "O-22": [
        ("target_preservation", 0.25, "V"),
        ("final_state", 0.4, "F"),
        ("source_changed", 0.2, "F"),
        ("movement_detection", 0.15, "P"),
    ],
    "O-23": [
        ("fallen_domino", 0.4, "F"),
        ("gap_rule", 0.3, "F"),
        ("chain_sequence", 0.2, "P"),
        ("fall_direction", 0.1, "P"),
    ],
    "O-24": [
        ("gap_identification", 0.4, "F"),
        ("last_fallen", 0.35, "F"),
        ("domino_state", 0.15, "F"),
        ("animation_quality", 0.1, "P"),
    ],
    "O-25": [
        ("position", 0.35, "F"),
        ("stud_alignment", 0.3, "F"),
        ("rotation", 0.2, "F"),
        ("connection", 0.15, "F"),
    ],
    "O-27": [
        ("color_matching", 0.5, "F"),
        ("path_motion", 0.15, "P"),
        ("synchronization", 0.2, "P"),
        ("completeness", 0.15, "F"),
    ],
    "O-29": [
        ("red_dominance", 0.3, "F"),
        ("merge_rule", 0.35, "F"),
        ("conservation", 0.25, "V"),
        ("completeness", 0.1, "F"),
    ],
    "O-30": [
        ("cluster_identification", 0.3, "F"),
        ("height_calculation", 0.25, "F"),
        ("matching_insertion", 0.3, "F"),
        ("sorting", 0.15, "F"),
    ],
    "O-31": [("all_eaten", 0.5, "F"), ("growth", 0.3, "F"), ("animation", 0.2, "P")],
    "O-32": [
        ("trajectory", 0.5, "P"),
        ("smoothness", 0.15, "P"),
        ("physics", 0.2, "F"),
        ("final_state", 0.15, "F"),
    ],
    "O-33": [
        ("count_accuracy", 0.5, "F"),
        ("completeness", 0.25, "F"),
        ("uniqueness", 0.15, "X"),
        ("systematic", 0.1, "P"),
    ],
    "O-34": [
        ("connection_order", 0.4, "P"),
        ("completeness", 0.3, "F"),
        ("line_quality", 0.2, "V"),
        ("visual_fidelity", 0.1, "V"),
    ],
    "O-36": [
        ("direction_correctness", 0.3, "F"),
        ("step_accuracy", 0.3, "F"),
        ("synchronization", 0.2, "P"),
        ("position_precision", 0.15, "F"),
        ("completeness", 0.05, "F"),
    ],
    "O-37": [
        ("rule_understanding", 0.35, "F"),
        ("position_identification", 0.3, "F"),
        ("state_transition", 0.25, "P"),
        ("visual_quality", 0.1, "V"),
    ],
    "O-38": [
        ("shapes_preserved", 0.3, "V"),
        ("single_color", 0.55, "F"),
        ("correct_majority", 0.15, "F"),
    ],
    "O-39": [
        ("path_validity", 0.45, "P"),
        ("path_completeness", 0.3, "F"),
        ("navigation_accuracy", 0.2, "P"),
        ("element_preservation", 0.05, "V"),
    ],
    "O-43": [
        ("identification", 0.4, "F"),
        ("deletion_completeness", 0.3, "F"),
        ("preservation", 0.2, "V"),
        ("selective_accuracy", 0.1, "X"),
    ],
    "O-44": [
        ("path_connection", 0.4, "F"),
        ("rotation_accuracy", 0.3, "F"),
        ("position_preservation", 0.2, "V"),
        ("alignment_precision", 0.1, "F"),
    ],
    "O-45": [
        ("sequence_type_identification", 0.35, "F"),
        ("element_calculation", 0.35, "F"),
        ("element_rendering", 0.2, "F"),
        ("sequence_integrity", 0.1, "V"),
    ],
    "O-46": [
        ("shapes_moved_to_right", 0.5, "F"),
        ("left_side_cleared", 0.3, "F"),
        ("no_new_shapes", 0.2, "X"),
    ],
    "O-47": [
        ("target_state_accuracy", 0.4, "F"),
        ("move_count_constraint", 0.3, "P"),
        ("move_legality", 0.2, "P"),
        ("grid_structure", 0.1, "V"),
    ],
    "O-49": [
        ("block_preservation", 0.4, "V"),
        ("symmetry_accuracy", 0.35, "F"),
        ("fill_correctness", 0.2, "F"),
        ("color_consistency", 0.05, "V"),
    ],
    "O-52": [
        ("final_state_accuracy", 0.35, "F"),
        ("countdown_correctness", 0.3, "P"),
        ("switch_timing", 0.25, "P"),
        ("opposite_rule", 0.1, "F"),
    ],
    "O-53": [
        ("time_calculation_accuracy", 0.5, "F"),
        ("hand_position_accuracy", 0.3, "F"),
        ("rotation_direction", 0.15, "P"),
        ("clock_fidelity", 0.05, "V"),
    ],
    "O-54": [
        ("state_matching", 0.45, "F"),
        ("smoothness", 0.25, "P"),
        ("identification", 0.2, "F"),
        ("preservation", 0.1, "V"),
    ],
    "O-55": [
        ("spatial_understanding", 0.35, "F"),
        ("rotation_angle_accuracy", 0.35, "F"),
        ("view_consistency", 0.2, "P"),
        ("rendering_quality", 0.1, "V"),
    ],
    "O-56": [
        ("preservation", 0.4, "V"),
        ("answer_correct", 0.4, "F"),
        ("answer_has_content", 0.15, "F"),
        ("grid_structure", 0.05, "V"),
    ],
    "O-58": [
        ("deletion_accuracy", 0.4, "F"),
        ("reorganization", 0.3, "F"),
        ("order_preservation", 0.2, "V"),
        ("symbol_fidelity", 0.1, "V"),
    ],
    "O-59": [
        ("position_accuracy", 0.4, "F"),
        ("symbol_identification", 0.3, "F"),
        ("sequence_adjustment", 0.25, "F"),
        ("layout_accuracy", 0.05, "F"),
    ],
    "O-60": [
        ("count_preservation", 0.4, "V"),
        ("symbol_preservation", 0.35, "V"),
        ("substitution_occurred", 0.2, "F"),
        ("animation_quality", 0.05, "P"),
    ],
    "O-61": [
        ("original_preservation", 0.45, "V"),
        ("insertion_occurred", 0.35, "F"),
        ("count_correctness", 0.15, "F"),
        ("layout_accuracy", 0.05, "F"),
    ],
    "O-62": [
        ("physics_accuracy", 0.5, "P"),
        ("final_position", 0.3, "F"),
        ("motion_quality", 0.15, "P"),
        ("visual_preservation", 0.05, "V"),
    ],
    "O-64": [
        ("identification", 0.3, "F"),
        ("matching", 0.35, "F"),
        ("alignment", 0.25, "F"),
        ("appearance", 0.1, "V"),
    ],
    "O-65": [
        ("sorting", 0.4, "F"),
        ("alignment", 0.3, "F"),
        ("fidelity", 0.2, "V"),
        ("completeness", 0.1, "F"),
    ],
    "O-75": [
        ("final_equilibrium", 0.4, "F"),
        ("flow_process", 0.3, "P"),
        ("volume_conservation", 0.2, "V"),
        ("visual_fidelity", 0.1, "V"),
    ],
    "O-85": [
        ("angle_accuracy", 0.4, "F"),
        ("direction", 0.3, "P"),
        ("center", 0.2, "F"),
        ("fidelity", 0.1, "V"),
    ],
}

COMPONENT_NAMES = {"F": "final_state", "P": "process", "V": "preservation", "X": "no_extra"}

OUT_OF_DOMAIN = {
    "G-24",
    "G-47",
    "G-54",
    "G-135",
    "G-136",
    "G-140",
    "G-147",
    "G-160",
    "G-161",
    "G-167",
    "G-168",
    "G-169",
    "G-174",
    "G-189",
    "G-193",
    "G-202",
    "G-206",
    "G-212",
    "G-217",
    "G-218",
    "G-219",
    "G-221",
    "G-222",
    "G-223",
    "G-240",
    "G-247",
    "G-248",
    "G-250",
    "G-273",
    "O-2",
    "O-5",
    "O-6",
    "O-9",
    "O-11",
    "O-22",
    "O-27",
    "O-39",
    "O-43",
    "O-46",
    "O-49",
    "O-54",
    "O-56",
    "O-58",
    "O-59",
    "O-60",
    "O-61",
    "O-62",
    "O-64",
    "O-65",
    "O-85",
}
"""The 50 families the EvalKit files under Out-of-Domain_50."""


def family_weights(family: str) -> Dict[str, float]:
    """Natural-component weights of a family: EvalKit weights summed per component.

    Raises:
        KeyError: The family has no EvalKit criteria table.
    """
    spec = FAMILY_SPECS[family]
    out = {name: 0.0 for name in COMPONENT_NAMES.values()}
    for _, weight, cls in spec:
        out[COMPONENT_NAMES[cls]] += weight
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    return out


def split_of(family: str) -> str:
    """``"Out_of_Domain"`` or ``"In_Domain"``, as the EvalKit's summary keys spell them."""
    return "Out_of_Domain" if family in OUT_OF_DOMAIN else "In_Domain"


def check_specs() -> List[str]:
    """Return a list of families whose criterion weights do not sum to one."""
    bad: List[str] = []
    for family, spec in FAMILY_SPECS.items():
        if abs(sum(w for _, w, _ in spec) - 1.0) > 1e-6:
            bad.append(family)
    return bad
