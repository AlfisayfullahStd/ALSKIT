"""Contoh 4: Misi GPS + Vision Centering + Drift Correction + Servo Drop."""

from alskit import Drone, ManualOverrideError, Waypoint

# Gaya A: Imperatif (paling fleksibel & mudah dibaca)
def run_imperative():
    with Drone(backend="mavros", yaw_mode="auto") as drone:
        drone.wait_guided()
        drone.lock_home(ref_lat=-7.95236071, ref_lon=112.61381494)
        drone.takeoff(1.2)

        # Naik ke 3m di home
        drone.goto(-7.95236071, 112.61381494, alt=3.0)

        # WP1: Menuju target 1 + centering + turun + drop servo
        drone.goto(-7.95261362, 112.61375264, alt=3.0)
        drone.center_target(tol=0.20, climb_max=2.0, stabilize_sec=0.8, apply_drift=True)

        drone.goto(-7.95261362, 112.61375264, alt=1.0)
        drone.center_target(tol=0.05, apply_drift=True)

        drone.goto(-7.95261362, 112.61375264, alt=0.2, yaw="lock")
        drone.servo(ch=5, pwm=1300, settle_before=1.0, settle_after=2.0)
        drone.goto(-7.95261362, 112.61375264, alt=3.0)

        # WP2: Menuju target 2 (otomatis tergeser oleh drift WP1)
        drone.goto(-7.95267519, 112.61410829, alt=3.0)
        drone.center_target(tol=0.20, climb_max=2.0, stabilize_sec=0.8, apply_drift=True)

        drone.goto(-7.95267519, 112.61410829, alt=1.0)
        drone.center_target(tol=0.05, apply_drift=True)

        drone.goto(-7.95267519, 112.61410829, alt=0.2, yaw="lock")
        drone.servo(ch=5, pwm=1900, settle_before=1.0, settle_after=2.0)
        drone.goto(-7.95267519, 112.61410829, alt=3.0)

        # Pulang & Landing
        drone.goto(-7.95236071, 112.61381494, alt=3.0)
        drone.land()


# Gaya B: Deklaratif pakai list Waypoint (enak kalau koordinat sering diganti)
MISSION = [
    Waypoint(-7.95236071, 112.61381494, alt=1.0, name="Home Ref"),
    Waypoint(-7.95236071, 112.61381494, alt=3.0),
    Waypoint(-7.95261362, 112.61375264, alt=3.0, vision=True, vision_tol=0.20),
    Waypoint(-7.95261362, 112.61375264, alt=1.0, vision=True, vision_tol=0.05),
    Waypoint(-7.95261362, 112.61375264, alt=0.2, yaw="lock", servo=True, servo_pwm=1300),
    Waypoint(-7.95261362, 112.61375264, alt=3.0),
    Waypoint(-7.95236071, 112.61381494, alt=3.0),
]


if __name__ == "__main__":
    try:
        run_imperative()
        # Atau:
        # with Drone(backend="mavros", yaw_mode="auto") as drone:
        #     drone.wait_guided()
        #     drone.takeoff(1.2)
        #     drone.run_waypoints(MISSION, lock_first_as_home=True, land_at_end=True)
    except ManualOverrideError as e:
        print(f"[MANUAL] RC takeover terdeteksi ({e.mode}).")
