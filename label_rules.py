from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RotorCase:
    rpm: float
    plane1_amp: float
    plane1_phase: float
    plane2_amp: float
    plane2_phase: float
    trial_mass_1: float
    trial_angle_1: float
    trial_radius_1: float
    trial_mass_2: float
    trial_angle_2: float
    trial_radius_2: float
    rotor_mass: float
    rotor_length: float
    rotor_diameter: float
    rotor_type: str = "rigid"   # later can be "flexible"


def classify_balance_state(
    plane1_amp: float,
    plane2_amp: float,
    balanced_threshold: float = 2.0
) -> str:
    """
    Classify whether the rotor is balanced or imbalanced
    based on vibration amplitudes.

    Rule:
    - If both amplitudes are below threshold -> balanced
    - Otherwise -> imbalanced
    """
    if plane1_amp < balanced_threshold and plane2_amp < balanced_threshold:
        return "balanced"
    return "imbalanced"


def classify_unbalance_type(
    plane1_amp: float,
    plane1_phase: float,
    plane2_amp: float,
    plane2_phase: float,
    amp_tolerance: float = 0.20,
    phase_tolerance_deg: float = 20.0
) -> str:
    """
    Simple rule-based unbalance classification.

    Labels:
    - static
    - couple
    - dynamic
    - quasi_static

    Logic (version 1, simplified):
    - static:
        amplitudes similar, phases similar
    - couple:
        amplitudes similar, phases about 180 apart
    - dynamic:
        amplitudes different, phases different
    - quasi_static:
        amplitudes somewhat similar, but phases not close enough
        to static/couple ideal patterns
    """

    amp_avg = (plane1_amp + plane2_amp) / 2.0
    if amp_avg == 0:
        return "static"

    amp_diff_ratio = abs(plane1_amp - plane2_amp) / amp_avg

    phase_diff = abs(plane1_phase - plane2_phase) % 360
    if phase_diff > 180:
        phase_diff = 360 - phase_diff

    amplitudes_similar = amp_diff_ratio <= amp_tolerance
    phases_similar = phase_diff <= phase_tolerance_deg
    phases_opposite = abs(phase_diff - 180) <= phase_tolerance_deg

    if amplitudes_similar and phases_similar:
        return "static"

    if amplitudes_similar and phases_opposite:
        return "couple"

    if amplitudes_similar and not phases_similar and not phases_opposite:
        return "quasi_static"

    return "dynamic"


def classify_rotor_class(
    rotor_mass: float,
    rotor_length: float,
    rotor_diameter: float
) -> str:
    """
    Simple family grouping for ML version 1.
    These are synthetic rotor classes, not serial numbers.

    You can change the cutoffs later.
    """

    slender_ratio = rotor_length / rotor_diameter if rotor_diameter != 0 else 0

    if rotor_mass < 20 and slender_ratio < 2.0:
        return "Rotor_Class_1"
    elif rotor_mass < 20 and slender_ratio >= 2.0:
        return "Rotor_Class_2"
    elif 20 <= rotor_mass < 40 and slender_ratio < 2.0:
        return "Rotor_Class_3"
    elif 20 <= rotor_mass < 40 and slender_ratio >= 2.0:
        return "Rotor_Class_4"
    elif 40 <= rotor_mass < 60 and slender_ratio < 2.0:
        return "Rotor_Class_5"
    elif 40 <= rotor_mass < 60 and slender_ratio >= 2.0:
        return "Rotor_Class_6"
    elif 60 <= rotor_mass < 80 and slender_ratio < 2.0:
        return "Rotor_Class_7"
    elif 60 <= rotor_mass < 80 and slender_ratio >= 2.0:
        return "Rotor_Class_8"
    elif rotor_mass >= 80 and slender_ratio < 2.0:
        return "Rotor_Class_9"
    else:
        return "Rotor_Class_10"


def label_rotor_case(case: RotorCase) -> dict:
    """
    Apply only the necessary ML labels to one rotor case.
    """

    balance_state = classify_balance_state(
        case.plane1_amp,
        case.plane2_amp
    )

    unbalance_type = classify_unbalance_type(
        case.plane1_amp,
        case.plane1_phase,
        case.plane2_amp,
        case.plane2_phase
    )

    return {
        "balance_state": balance_state,
        "unbalance_type": unbalance_type
    }