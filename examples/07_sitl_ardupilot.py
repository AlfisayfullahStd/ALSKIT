"""Contoh 7: Uji terbang di ArduPilot SITL nyata lewat Direct MAVLink (tanpa ROS2).

Jalankan dulu SITL di WSL2/Linux:
    sim_vehicle.py -v ArduCopter --console --map

Lalu jalankan script ini:
    python examples/07_sitl_ardupilot.py
"""

from alskit import Drone, ManualOverrideError, SafetyLimits


def main():
    limits = SafetyLimits(
        max_alt_m=15.0,
        max_radius_m=50.0,
        min_battery_v=10.5,
        require_gps_fix=True,
        min_satellites=6,
    )

    with Drone(
        backend="mavlink",
        connection="udp:127.0.0.1:14550",
        yaw_mode="auto",
        safety_limits=limits,
        log_path="logs/sitl_run.jsonl",
    ) as drone:
        print("Terhubung ke SITL:", drone.state)
        print("WP_YAW_BEHAVIOR =", drone.get_param("WP_YAW_BEHAVIOR"))

        drone.set_mode("GUIDED")
        drone.wait_guided(timeout=10.0)
        drone.takeoff(3.0)

        drone.forward(4.0, speed=1.0)
        drone.right(3.0, speed=1.0, yaw="lock")
        drone.backward(4.0, speed=1.0, yaw="lock")
        drone.left(3.0, speed=1.0, yaw="lock")

        drone.land()


if __name__ == "__main__":
    try:
        main()
    except ManualOverrideError as e:
        print(f"[MANUAL OVERRIDE] Mode berubah ke {e.mode}, script berhenti aman.")
