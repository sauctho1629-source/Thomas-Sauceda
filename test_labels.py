from label_rules import RotorCase, label_rotor_case

case = RotorCase(
    rpm=2961.4,
    plane1_amp=2.34,
    plane1_phase=343.3,
    plane2_amp=2.05,
    plane2_phase=21.14,
    trial_mass_1=0.290,
    trial_angle_1=206,
    trial_radius_1=2.25,
    trial_mass_2=0.270,
    trial_angle_2=9,
    trial_radius_2=2.25,
    rotor_mass=35.0,
    rotor_length=0.75,
    rotor_diameter=0.40,
    rotor_type="rigid"
)

labels = label_rotor_case(case)

print(labels)