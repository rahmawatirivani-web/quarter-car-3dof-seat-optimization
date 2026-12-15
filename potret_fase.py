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

v_kmh = 40.0
v = v_kmh / 3.6
A, L = 0.06, 0.8  # Bump 6 cm pada 40 km/jam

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

    t_span = (0, 3.0) # Waktu simulasi 3 detik untuk melihat peluruhan penuh
    t_eval = np.linspace(0, 3.0, 3000)
    Y0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    sol = solve_ivp(system_ode, t_span, Y0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-9)
    
    z3 = sol.y[4]       # Simpangan penumpang (m)
    v3 = sol.y[5]       # Kecepatan vertikal penumpang (m/s)
    return z3, v3

# Run simulasi
z3_base, v3_base = run_simulation(10000.0, 300.0)
z3_opt, v3_opt = run_simulation(4000.0, 600.0)

# ==========================================
# 2. VISUALISASI POTRET FASE
# ==========================================
plt.figure(figsize=(9, 7))

# Plot Lintasan Ruang Fase
plt.plot(z3_base, v3_base, 'r', linewidth=1.5, label='Kursi Baseline ($k_3=10k, c_3=300$)', alpha=0.8)
plt.plot(z3_opt, v3_opt, 'b', linewidth=1.8, label='Kursi Optimum ($k_3=4k, c_3=600$)', alpha=0.9)

# Mark titik awal (0,0)
plt.plot(0, 0, 'ko', markersize=8, label='Titik Setimbang (0,0)')

plt.title('Potret Fase Ruang Keadaan Penumpang: Simpangan $z_3$ vs Kecepatan $\\dot{z}_3$')
plt.xlabel('Simpangan Penumpang $z_3$ (m)')
plt.ylabel('Kecepatan Vertikal Penumpang $\\dot{z}_3$ (m/s)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')

plt.tight_layout()
plt.savefig('grafik_potret_fase.png', dpi=300)
print(f"[SUCCESS] Grafik potret fase berhasil dibuat dan disimpan sebagai 'grafik_potret_fase.png'")
