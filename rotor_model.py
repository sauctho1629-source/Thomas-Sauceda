import numpy as np


def polar_to_complex(mass, radius, angle_deg):
    angle_rad = np.deg2rad(angle_deg)
    return mass * radius * np.exp(1j * angle_rad)


def force_from_unbalance(unbalance_magnitude, rpm):
    omega = 2 * np.pi * rpm / 60.0
    return unbalance_magnitude * omega**2


def generate_two_plane_simulation(
    front_mass=0.020,
    front_radius=0.050,
    front_angle=30.0,
    rear_mass=0.015,
    rear_radius=0.045,
    rear_angle=210.0,
    rpm_min=500,
    rpm_max=3600,
    n_points=200,
    correction_efficiency=0.90,
    angle_error_deg=8.0
):
    rpm_values = np.linspace(rpm_min, rpm_max, n_points)

    front_vector = polar_to_complex(front_mass, front_radius, front_angle)
    rear_vector = polar_to_complex(rear_mass, rear_radius, rear_angle)

    total_before = front_vector + rear_vector
    before_magnitude = np.abs(total_before)
    before_force = force_from_unbalance(before_magnitude, rpm_values)

    front_correction_angle = (front_angle + 180 + angle_error_deg) % 360
    rear_correction_angle = (rear_angle + 180 + angle_error_deg) % 360

    front_correction_mass = front_mass * correction_efficiency
    rear_correction_mass = rear_mass * correction_efficiency

    front_correction = polar_to_complex(
        front_correction_mass, front_radius, front_correction_angle
    )
    rear_correction = polar_to_complex(
        rear_correction_mass, rear_radius, rear_correction_angle
    )

    total_after = (front_vector + front_correction) + (rear_vector + rear_correction)
    after_magnitude = np.abs(total_after)
    after_force = force_from_unbalance(after_magnitude, rpm_values)

    results = {
        "front_correction_mass": round(front_correction_mass, 4),
        "front_correction_radius": front_radius,
        "front_correction_angle": round(front_correction_angle, 2),

        "rear_correction_mass": round(rear_correction_mass, 4),
        "rear_correction_radius": rear_radius,
        "rear_correction_angle": round(rear_correction_angle, 2),

        "before_unbalance": round(before_magnitude, 6),
        "after_unbalance": round(after_magnitude, 6),

        "correction_efficiency": correction_efficiency,
        "angle_error_deg": angle_error_deg,

        "front_vector_real": float(np.real(front_vector)),
        "front_vector_imag": float(np.imag(front_vector)),
        "rear_vector_real": float(np.real(rear_vector)),
        "rear_vector_imag": float(np.imag(rear_vector)),
        "front_correction_real": float(np.real(front_correction)),
        "front_correction_imag": float(np.imag(front_correction)),
        "rear_correction_real": float(np.real(rear_correction)),
        "rear_correction_imag": float(np.imag(rear_correction)),
        "total_before_real": float(np.real(total_before)),
        "total_before_imag": float(np.imag(total_before)),
        "total_after_real": float(np.real(total_after)),
        "total_after_imag": float(np.imag(total_after)),
    }

    return rpm_values, before_force, after_force, results