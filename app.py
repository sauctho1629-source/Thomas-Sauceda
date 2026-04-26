from flask import Flask, render_template, send_file, request, jsonify 
from predictor import predict_case
import io
import matplotlib.pyplot as plt
import os

from rotor_model import generate_two_plane_simulation

app = Flask(__name__)


@app.route("/")
def index():

    front_mass = float(request.args.get("front_mass", 0.020))
    front_radius = float(request.args.get("front_radius", 0.050))
    front_angle = float(request.args.get("front_angle", 30))

    rear_mass = float(request.args.get("rear_mass", 0.015))
    rear_radius = float(request.args.get("rear_radius", 0.045))
    rear_angle = float(request.args.get("rear_angle", 210))

    rpm_min = int(request.args.get("rpm_min", 500))
    rpm_max = int(request.args.get("rpm_max", 3600))

    correction_efficiency = float(request.args.get("correction_efficiency", 0.90))
    angle_error_deg = float(request.args.get("angle_error_deg", 8.0))

    rpm, before_force, after_force, results = generate_two_plane_simulation(
        front_mass, front_radius, front_angle,
        rear_mass, rear_radius, rear_angle,
        rpm_min, rpm_max,
        200,
        correction_efficiency,
        angle_error_deg
    )

    return render_template(
        "index.html",
        results=results,
        front_mass=front_mass,
        front_radius=front_radius,
        front_angle=front_angle,
        rear_mass=rear_mass,
        rear_radius=rear_radius,
        rear_angle=rear_angle,
        rpm_min=rpm_min,
        rpm_max=rpm_max,
        correction_efficiency=correction_efficiency,
        angle_error_deg=angle_error_deg
    )

@app.route("/plot.png")
def plot():

    front_mass = float(request.args.get("front_mass", 0.020))
    front_radius = float(request.args.get("front_radius", 0.050))
    front_angle = float(request.args.get("front_angle", 30))

    rear_mass = float(request.args.get("rear_mass", 0.015))
    rear_radius = float(request.args.get("rear_radius", 0.045))
    rear_angle = float(request.args.get("rear_angle", 210))

    rpm_min = int(request.args.get("rpm_min", 500))
    rpm_max = int(request.args.get("rpm_max", 3600))

    correction_efficiency = float(request.args.get("correction_efficiency", 0.90))
    angle_error_deg = float(request.args.get("angle_error_deg", 8.0))

    rpm, before_force, after_force, results = generate_two_plane_simulation(
        front_mass, front_radius, front_angle,
        rear_mass, rear_radius, rear_angle,
        rpm_min, rpm_max,
        200,
        correction_efficiency,
        angle_error_deg
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rpm, before_force, label="Before Balancing")
    ax.plot(rpm, after_force, label="After Balancing")
    ax.legend()
    ax.set_title("Two-Plane Rotor Balancing")
    ax.set_xlabel("RPM")
    ax.set_ylabel("Force (N)")
    ax.grid()

    img = io.BytesIO()
    plt.savefig(img, format="png", bbox_inches="tight")
    plt.close(fig)
    img.seek(0)

    return send_file(img, mimetype="image/png")


@app.route("/results")
def results():
    front_mass = float(request.args.get("front_mass", 0.020))
    front_radius = float(request.args.get("front_radius", 0.050))
    front_angle = float(request.args.get("front_angle", 30))

    rear_mass = float(request.args.get("rear_mass", 0.015))
    rear_radius = float(request.args.get("rear_radius", 0.045))
    rear_angle = float(request.args.get("rear_angle", 210))

    rpm_min = int(request.args.get("rpm_min", 500))
    rpm_max = int(request.args.get("rpm_max", 3600))

    correction_efficiency = float(request.args.get("correction_efficiency", 0.90))
    angle_error_deg = float(request.args.get("angle_error_deg", 8.0))

    rpm, before_force, after_force, results = generate_two_plane_simulation(
        front_mass, front_radius, front_angle,
        rear_mass, rear_radius, rear_angle,
        rpm_min, rpm_max,
        200,
        correction_efficiency,
        angle_error_deg
    )

    return jsonify(results)

@app.route("/vector_plot.png")
def vector_plot():
    import io
    import matplotlib.pyplot as plt
    import numpy as np

    front_mass = float(request.args.get("front_mass", 0.020))
    front_radius = float(request.args.get("front_radius", 0.050))
    front_angle = float(request.args.get("front_angle", 30.0))

    rear_mass = float(request.args.get("rear_mass", 0.015))
    rear_radius = float(request.args.get("rear_radius", 0.045))
    rear_angle = float(request.args.get("rear_angle", 210.0))

    correction_efficiency = float(request.args.get("correction_efficiency", 0.90))
    angle_error_deg = float(request.args.get("angle_error_deg", 8.0))

    def polar_to_complex(mass, radius, angle_deg):
        angle_rad = np.deg2rad(angle_deg)
        return mass * radius * np.exp(1j * angle_rad)

    front_vector = polar_to_complex(front_mass, front_radius, front_angle)
    rear_vector = polar_to_complex(rear_mass, rear_radius, rear_angle)

    net_before = front_vector + rear_vector

    correction_angle = (np.rad2deg(np.angle(net_before)) + 180 + angle_error_deg) % 360
    correction_mass = abs(net_before) * correction_efficiency
    correction_vector = polar_to_complex(correction_mass, 1.0, correction_angle)

    net_after = net_before + correction_vector

    fig, ax = plt.subplots(figsize=(7, 7))

    def draw_vector(vec, label, color, linewidth=2):
        ax.quiver(
            0, 0,
            vec.real, vec.imag,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.01,
            color=color,
            label=label
        )

    draw_vector(front_vector, "Front Imbalance", "red")
    draw_vector(rear_vector, "Rear Imbalance", "orange")
    draw_vector(net_before, "Net Before", "black")
    draw_vector(correction_vector, "Correction Vector", "green")
    draw_vector(net_after, "Net After", "blue")

    max_val = max(
        abs(front_vector),
        abs(rear_vector),
        abs(net_before),
        abs(correction_vector),
        abs(net_after)
    ) * 1.4

    ax.set_xlim(-max_val, max_val)
    ax.set_ylim(-max_val, max_val)

    ax.axhline(0, linewidth=1)
    ax.axvline(0, linewidth=1)
    ax.grid(True)

    ax.set_title("Clean Two-Plane Balancing Vector Diagram")
    ax.set_xlabel("Real Axis")
    ax.set_ylabel("Imaginary Axis")
    ax.legend(loc="upper right")

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close(fig)

    return send_file(buf, mimetype="image/png")

@app.route("/ml_predict", methods=["POST"])
def ml_predict():
    model_type = request.form.get("model_type", "rf")
    data = {
        "rpm": float(request.form["rpm"]),
        "plane1_amp": float(request.form["p1_amp"]),
        "plane1_phase": float(request.form["p1_phase"]),
        "plane2_amp": float(request.form["p2_amp"]),
        "plane2_phase": float(request.form["p2_phase"]),
        "trial_mass": float(request.form["trial_mass"]),
        "trial_angle": float(request.form["trial_angle"]),
        "trial_radius": float(request.form["trial_radius"]),
    }

    result = predict_case(data, model_type=model_type)

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True, port=5001)app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))