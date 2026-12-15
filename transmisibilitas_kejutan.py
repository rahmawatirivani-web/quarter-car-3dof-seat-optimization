import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==========================================
# 1. PARAMETER SISTEM 3-DOF
# ==========================================
m1, m2, m3 = 45.0, 320.0, 75.0
k1, k2, c2 = 190000.0, 22000.0, 1500.0
d_max, k_bump = 0.08, 5e6
g = 9.81

# Profil Jalan (Speed Bump 6 cm pada 40 km/jam)
v_kmh = 40.0
v = v_kmh / 3.6
A, L = 0.06, 0.8

def road_profile(t):
    x = v * t
    if 0 <= x <= L:
        y = (A / 2) * (1 - np.cos(2 * np.pi * x / L))
        dy_dt = (A * np.pi * v / L) * np.sin(2 * np.pi * x / L)
    else:
        y, dy_dt = 0.0, 0.0
    return y, dy_dt

def run_simulation(k3_val, c3_val):
    def system_ode(t, Y):
        z1, v1, z2, v2, z3, v3 = Y
        y, dy_dt = road_profile(t)
        
        # Gaya Ban (Tire Lift-Off)
        F_tire = k1 * (y - z1)
        if F_tire < -m1 * g:
            F_tire = -m1 * g
            
        # Gaya Suspensi + Bump Stop
        deflection_susp = z1 - z2
        F_bump = 0.0
        if abs(deflection_susp) > d_max:
            F_bump = k_bump * (abs(deflection_susp) - d_max)**3 * np.sign(deflection_susp)
            
        F_susp = k2 * (z1 - z2) + c2 * (v1 - v2) + F_bump
        F_seat = k3_val * (z2 - z3) + c3_val * (v2 - v3)
        
        return [v1, (F_tire - F_susp)/m1, v2, (F_susp - F_seat)/m2, v3, F_seat/m3]

    t_span = (0, 2.0)
    t_eval = np.linspace(0, 2.0, 2000)
    Y0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    sol = solve_ivp(system_ode, t_span, Y0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-9)
    
    # Ekstraksi Akselerasi Sasis (z2_ddot) & Penumpang (z3_ddot)
    z2_ddot = np.zeros_like(sol.t)
    z3_ddot = np.zeros_like(sol.t)
    for i, t in enumerate(sol.t):
        res = system_ode(t, sol.y[:, i])
        z2_ddot[i] = res[3]
        z3_ddot[i] = res[5]
        
    a_rms_seat = np.sqrt(np.mean(z3_ddot**2))
    return sol.t, z2_ddot, z3_ddot, a_rms_seat

# Jalankan Simulasi Baseline dan Optimum
t, z2_ddot_base, z3_ddot_base, rms_base = run_simulation(10000.0, 300.0)
_, _, z3_ddot_opt, rms_opt = run_simulation(4000.0, 600.0)

# Peak Acceleration
peak_chassis = np.max(np.abs(z2_ddot_base))
peak_seat_base = np.max(np.abs(z3_ddot_base))
peak_seat_opt = np.max(np.abs(z3_ddot_opt))

# ==========================================
# 2. VISUALISASI GRAFIK TRANSMISIBILITAS
# ==========================================
plt.figure(figsize=(10, 6))

plt.plot(t, z2_ddot_base, 'gray', linestyle='--', linewidth=1.5, label=f'Akselerasi Sasis $\\ddot{{z}}_2$ (Puncak = {peak_chassis:.2f} m/s²)', alpha=0.7)
plt.plot(t, z3_ddot_base, 'r', linewidth=1.8, label=f'Penumpang - Baseline ($k_3=10k, c_3=300$) (RMS = {rms_base:.2f} m/s²)')
plt.plot(t, z3_ddot_opt, 'b', linewidth=2.0, label=f'Penumpang - Optimum ($k_3=4k, c_3=600$) (RMS = {rms_opt:.2f} m/s²)')

plt.axhline(y=0.315, color='g', linestyle=':', label='Batas Nyaman ISO 2631 (0.315 m/s²)')
plt.xlabel('Waktu (detik)')
plt.ylabel('Percepatan (m/s²)')
plt.title('Grafik Transmisibilitas Kejutan: Sasis vs Penumpang')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')

plt.tight_layout()
plt.savefig('grafik_transmisibilitas_kejutan.png', dpi=300)
print(f"[SUCCESS] Grafik transmisibilitas berhasil dibuat dan disimpan sebagai 'grafik_transmisibilitas_kejutan.png'")
print(f"Puncak Hentakan Sasis    : {peak_chassis:.2f} m/s²")
print(f"Puncak Penumpang Baseline: {peak_seat_base:.2f} m/s² (RMS: {rms_base:.2f} m/s²)")
print(f"Puncak Penumpang Optimum : {peak_seat_opt:.2f} m/s² (RMS: {rms_opt:.2f} m/s²)")
