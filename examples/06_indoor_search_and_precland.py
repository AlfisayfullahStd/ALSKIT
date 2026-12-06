"""Contoh 6: Misi indoor (tanpa GPS), area search spiral, precision landing, safety geofence, & blackbox."""

from pathlib import Path
import tempfile

from alskit import (
    Drone,
    GeofenceViolationError,
    MockBackend,
    SafetyLimits,
)


def main():
    mock = MockBackend(realtime=False)
    # Target berada di koordinat lokal (x_east=+1.5m, y_north=+2.2m)
    mock.set_local_target(x_east=1.5, y_north=2.2, label="aruco_pad")

    limits = SafetyLimits(
        max_alt_m=6.0,
        max_radius_m=10.0,
        min_battery_v=14.2,
        low_battery_action="RTL",
    )

    with tempfile.TemporaryDirectory() as tmp:
        log_file = Path(tmp) / "indoor_blackbox.jsonl"
        with Drone(
            backend=mock,
            yaw_mode="lock",
            altitude_source="rangefinder",
            safety_limits=limits,
            log_path=log_file,
        ) as drone:
            drone.takeoff(2.5)
            print(f"Takeoff OK | rangefinder={drone.rangefinder_m:.2f}m | batt={drone.battery.voltage:.1f}V")

            # Uji geofence (harus ditolak sebelum mengirim perintah keluar batas!)
            try:
                drone.goto_local(25.0, 0.0, 2.5)
            except GeofenceViolationError as err:
                print(f"Geofence aktif memblokir target liar: {err}")

            # Terbang indoor ke dekat area pencarian
            drone.goto_local(0.5, 1.0, 2.5)

            # Pola spiral mencari target (berhenti seketika begitu target terdeteksi)
            found = drone.search_spiral(max_radius=3.0, step=1.0, speed=0.8, stop_on_detect=True)
            print(f"Search spiral found={found} | pose={drone.pose}")

            # Precision landing bertahap (2.0m -> 1.0m -> 0.5m -> LAND)
            res = drone.land_on_target(
                stages=(2.0, 1.0, 0.5),
                tol_stages=(0.20, 0.12, 0.08),
                hold_sec=0.4,
                use_mavlink_plnd=True,
            )
            print(
                f"Precision landing selesai | locked={res.locked} "
                f"plnd_packets={len(mock.landing_target_log)} armed={drone.is_armed}"
            )

        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        print(f"Blackbox log tersimpan: {len(lines)} event tercatat.")


if __name__ == "__main__":
    main()
