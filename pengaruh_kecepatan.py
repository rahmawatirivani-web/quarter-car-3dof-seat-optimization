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

A, L = 0.06, 0.8  # Bump 6 cm, panjang 0.8 m

def simulate_v(v_kmh, k3_val, c3_val):
    v = v_kmh / 3.6
    
    def road_profile(t):
        x = v * t
        if 0 <= x <= L:
            y = (A / 2) * (1 - np.cos(2 * np.pi * x / L))
            dy_dt = (A * np.pi * v / L) * np.sin(2 * np.pi * x / L)
        else:
            y, dy_dt = 0.0, 0.0
        return y, dy_dt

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

    t_span = (0, 2.5)
    t_eval = np.linspace(0, 2.5, 2500)
    Y0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    sol = solve_ivp(system_ode, t_span, Y0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-9)
    
    z3_ddot = np.zeros_like(sol.t)
    for i, t in enumerate(sol.t):
        z3_ddot[i] = system_ode(t, sol.y[:, i])[5]
        
    a_rms = np.sqrt(np.mean(z3_ddot**2))
    return a_rms

# ==========================================
# 2. RUN EXPERIMENT VARIASI KECEPATAN
# ==========================================
v_list = np.arange(10, 65, 5)  # 10, 15, 20, ..., 60 km/jam
rms_baseline = []
rms_optimum = []

print("--> Menjalankan simulasi variasi kecepatan (10 - 60 km/jam)...")
for v_val in v_list:
    rms_b = simulate_v(v_val, 10000.0, 300.0)
    rms_o = simulate_v(v_val, 4000.0, 600.0)
    rms_baseline.append(rms_b)
    rms_optimum.append(rms_o)
    print(f"  v = {v_val} km/jam | Baseline RMS: {rms_b:.2f} m/s² | Optimum RMS: {rms_o:.2f} m/s²")

# ==========================================
# 3. VISUALISASI GRAFIK KECEPATAN VS A_RMS
# ==========================================
plt.figure(figsize=(9, 6))

plt.plot(v_list, rms_baseline, 'r-o', linewidth=2.0, markersize=6, label='Kursi Baseline ($k_3=10k, c_3=300$)')
plt.plot(v_list, rms_optimum, 'b-s', linewidth=2.0, markersize=6, label='Kursi Optimum ($k_3=4k, c_3=600$)')

# Garis ambang batas ISO 2631
plt.axhline(y=0.315, color='g', linestyle=':', label='Batas Nyaman ISO 2631 (0.315 m/s²)')

plt.title('Pengaruh Kecepatan Kendaraan terhadap Nilai RMS Acceleration ISO 2631')
plt.xlabel('Kecepatan Kendaraan $v$ (km/jam)')
plt.ylabel('RMS Acceleration $a_{\\text{rms}}$ (m/s²)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper left')

plt.tight_layout()
plt.savefig('grafik_pengaruh_kecepatan.png', dpi=300)
print(f"[SUCCESS] Grafik berhasil dibuat dan disimpan sebagai 'grafik_pengaruh_kecepatan.png'")
