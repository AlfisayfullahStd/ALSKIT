"""Contoh 3: Gerakan dasar intuitif (+forward, +right, +up) & mode Yaw ArduPilot."""

from alskit import Drone, ManualOverrideError

try:
    # yaw_mode="lock" menjaga hadap drone tetap lurus saat geser kiri/kanan/mundur
    with Drone(backend="mavros", yaw_mode="lock") as drone:
        drone.wait_guided()
        drone.takeoff(1.5)

        # Semua jarak dalam meter, relatif terhadap badan drone
        drone.forward(2.0, speed=0.6)     # Maju 2m tanpa belok
        drone.backward(1.0, speed=0.5)    # Mundur 1m (langsung mundur!)
        drone.right(1.5, speed=0.5)       # Geser kanan 1.5m
        drone.left(1.5, speed=0.5)        # Geser kiri 1.5m
        drone.up(0.5)                     # Naik 0.5m
        drone.down(0.5)                   # Turun 0.5m

        # Kontrol yaw eksplisit
        drone.yaw_rel(+90)                # Putar kanan 90 derajat
        drone.yaw(0)                      # Hadap Utara (0 derajat kompas)

        # Override yaw hanya untuk 1 perintah
        drone.move(forward=2.0, yaw="auto")

        drone.land()
except ManualOverrideError as e:
    print(f"[MANUAL] Pilot mengambil alih lewat RC ({e.mode}).")
