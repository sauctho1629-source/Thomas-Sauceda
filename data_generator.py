from __future__ import annotations

import csv
import math
import os
import random
from typing import List, Dict

from label_rules import RotorCase, label_rotor_case


def wrap_angle(angle_deg: float) -> float:
    """Keep angle between 0 and 360."""
    return angle_deg % 360


def generate_phases_for_unbalance(unbalance_type: str) -> tuple[float, float]:
    """
    Generate phase patterns for different unbalance types.

    static:
        phases similar
    couple:
        phases about 180 apart
    quasi_static:
        amplitudes similar, phases not close and not opposite
    dynamic:
        more irregular phase relationship
    """
    base = random.uniform(0, 360)

    if unbalance_type == "static":
        p1 = base
        p2 = base + random.uniform(-10, 10)

    elif unbalance_type == "couple":
        p1 = base
        p2 = base + 180 + random.uniform(-10, 10)

    elif unbalance_type == "quasi_static":
        p1 = base
        # avoid too close or too opposite
        offset_choices = [
            random.uniform(35, 80),
            random.uniform(100, 145),
            random.uniform(215, 260),
            random.uniform(280, 325)
        ]
        p2 = base + random.choice(offset_choices)

    else:  # dynamic
        p1 = random.uniform(0, 360)
        p2 = random.uniform(0, 360)

    return wrap_angle(p1), wrap_angle(p2)


def generate_amplitudes_for_unbalance(
    unbalance_type: str,
    balance_state: str
) -> tuple[float, float]:
    """
    Generate plane amplitudes in mm/s.

    balanced:
        smaller amplitudes
    imbalanced:
        larger amplitudes

    static/couple/quasi_static:
        amplitudes more similar
    dynamic:
        amplitudes can differ more
    """

    if balance_state == "balanced":
        base_amp = random.uniform(0.3, 1.8)
    else:
        base_amp = random.uniform(2.5, 12.0)

    if unbalance_type in {"static", "couple", "quasi_static"}:
        a1 = base_amp * random.uniform(0.9, 1.1)
        a2 = base_amp * random.uniform(0.9, 1.1)
    else:  # dynamic
        a1 = base_amp * random.uniform(0.7, 1.4)
        a2 = base_amp * random.uniform(0.7, 1.4)

    return round(a1, 4), round(a2, 4)


def simulate_trial_response(
    amp: float,
    phase: float,
    trial_mass: float
) -> tuple[float, float]:
    """
    Very simple synthetic response after adding a trial mass.
    This is not a full balancing solver; it just creates realistic-looking
    shifted amplitude and phase values for ML training.
    """

    amp_shift = random.uniform(-0.35, 0.50) * max(trial_mass, 0.01) * 10
    new_amp = max(0.05, amp + amp_shift)

    phase_shift = random.uniform(-25, 25) + trial_mass * random.uniform(5, 20)
    new_phase = wrap_angle(phase + phase_shift)

    return round(new_amp, 4), round(new_phase, 3)


def generate_one_case() -> Dict[str, object]:
    """
    Generate one simplified synthetic rotor balancing case.
    """

    rpm = round(random.uniform(600, 3600), 2)

    unbalance_type = random.choice(["static", "couple", "dynamic", "quasi_static"])
    balance_state_target = random.choice(["balanced", "imbalanced"])

    plane1_phase, plane2_phase = generate_phases_for_unbalance(unbalance_type)
    plane1_amp, plane2_amp = generate_amplitudes_for_unbalance(
        unbalance_type,
        balance_state_target
    )

    trial_mass = round(random.uniform(1.0, 20.0), 3)     # grams
    trial_angle = round(random.uniform(0, 360), 3)       # degrees
    trial_radius = round(random.uniform(1.0, 5.0), 3)    # inches

    # For labeling, we still create a RotorCase but only use what is needed
    case = RotorCase(
        rpm=rpm,
        plane1_amp=plane1_amp,
        plane1_phase=plane1_phase,
        plane2_amp=plane2_amp,
        plane2_phase=plane2_phase,
        trial_mass_1=trial_mass,
        trial_angle_1=trial_angle,
        trial_radius_1=trial_radius,
        trial_mass_2=trial_mass,
        trial_angle_2=trial_angle,
        trial_radius_2=trial_radius,
        rotor_mass=0.0,
        rotor_length=0.0,
        rotor_diameter=1.0,
        rotor_type="rigid"
    )

    labels = label_rotor_case(case)

    row = {
        "rpm": rpm,
        "plane1_amp": plane1_amp,
        "plane1_phase": plane1_phase,
        "plane2_amp": plane2_amp,
        "plane2_phase": plane2_phase,
        "trial_mass": trial_mass,
        "trial_angle": trial_angle,
        "trial_radius": trial_radius,
        "balance_state": labels["balance_state"],
        "unbalance_type": labels["unbalance_type"]
    }

    return row


def generate_dataset(n_samples: int = 2000) -> List[Dict[str, object]]:
    return [generate_one_case() for _ in range(n_samples)]


def save_dataset(rows: List[Dict[str, object]], output_path: str) -> None:
    if not rows:
        raise ValueError("No rows to save.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fieldnames = list(rows[0].keys())

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    random.seed(42)

    output_path = os.path.join("ml_data", "synthetic_rotor_data.csv")
    rows = generate_dataset(n_samples=3000)
    save_dataset(rows, output_path)

    print(f"Saved {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()