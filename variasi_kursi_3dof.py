import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# 1. PARAMETER STASIONER KENDARAAN (Chen et al. & Verros et al.)
# ==============================================================================
m1, m2, m3 = 45.0, 320.0, 75.0         # Massa roda, sasis, penumpang (kg)
k1, k2, c2 = 190000.0, 22000.0, 1500.0 # Ban & Suspensi Sasis
d_max, k_bump = 0.08, 5e6              # Non-linier Bump Stop
g = 9.81                               # Percepatan gravitasi (m/s^2)

# Gangguan Jalan (Bump 6 cm pada 40 km/jam)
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

# Solver ODE 3-DOF Generic (Menerima input variasi k3 dan c3)
def simulate_3dof(k3_val, c3_val):
    def system_ode(t, Y):
        z1, v1, z2, v2, z3, v3 = Y
        y, dy_dt = road_profile(t)
        
        # Gaya Ban (Tire Lift-Off)
        F_tire = k1 * (y - z1)
        if F_tire < -m1 * g:
            F_tire = -m1 * g
            
        # Gaya Suspensi Sasis + Bump Stop
        deflection_susp = z1 - z2
        F_bump = 0.0
        if abs(deflection_susp) > d_max:
            F_bump = k_bump * (abs(deflection_susp) - d_max)**3 * np.sign(deflection_susp)
            
        F_susp = k2 * (z1 - z2) + c2 * (v1 - v2) + F_bump
        
        # Gaya Kursi (Berdasarkan variasi k3 dan c3)
        F_seat = k3_val * (z2 - z3) + c3_val * (v2 - v3)
        
        return [v1, (F_tire - F_susp)/m1, v2, (F_susp - F_seat)/m2, v3, F_seat/m3]

    t_span = (0, 2.0)
    t_eval = np.linspace(0, 2.0, 2000)
    Y0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    sol = solve_ivp(system_ode, t_span, Y0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-9)
    
    # Hitung Akselerasi z3_ddot & RMS Acceleration
    z3_ddot = np.zeros_like(sol.t)
    for i, t in enumerate(sol.t):
        z3_ddot[i] = system_ode(t, sol.y[:, i])[5]
        
    a_rms = np.sqrt(np.mean(z3_ddot**2))
    return sol.t, sol.y[4], z3_ddot, a_rms

# ==============================================================================
# 2. EKSPERIMEN 1: PERBANDINGAN 3 KARAKTERISTIK KURSI SPECIFIC
# ==============================================================================
cases = {
    'Kursi Empuk (Underdamped)': {'k3': 4000.0, 'c3': 100.0, 'color': 'orange'},
    'Kursi Kaku (Over-stiff)':    {'k3': 25000.0, 'c3': 800.0, 'color': 'red'},
    'Kursi Moderat (Baseline)':   {'k3': 10000.0, 'c3': 300.0, 'color': 'blue'}
}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# Plot Profil Jalan
road_y = [road_profile(t)[0] for t in np.linspace(0, 2.0, 2000)]
ax1.plot(np.linspace(0, 2.0, 2000), road_y, 'k--', label='Profil Jalan $y(t)$', alpha=0.7)

print("--> Menjalankan Simulasi Variasi Karakteristik Kursi...")
for label, p in cases.items():
    t, z3, z3_ddot, a_rms = simulate_3dof(p['k3'], p['c3'])
    ax1.plot(t, z3, label=f"{label} ($z_3$)", color=p['color'])
    ax2.plot(t, z3_ddot, label=f"{label} (RMS = {a_rms:.2f} m/s²)", color=p['color'])

ax1.set_ylabel('Perpindahan (m)')
ax1.set_title('Perbandingan Respon Simpangan Penumpang ($z_3$)')
ax1.grid(True)
ax1.legend()

ax2.axhline(y=0.315, color='g', linestyle=':', label='Batas Nyaman ISO 2631 (0.315 m/s²)')
ax2.set_xlabel('Waktu (detik)')
ax2.set_ylabel('Percepatan (m/s²)')
ax2.set_title('Perbandingan Respon Akselerasi Penumpang ($\\ddot{z}_3$)')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.savefig('grafik_perbandingan_variasi_kursi.png', dpi=300)
print("[SUCCESS] Gambar 1: 'grafik_perbandingan_variasi_kursi.png' berhasil dibuat!")

# ==============================================================================
# 3. EKSPERIMEN 2: PEMETAAN KONTUR SPASIAL PARAMETER (k3 vs c3 vs a_rms)
# ==============================================================================
print("--> Memulai Parametric Sweep (k3 vs c3) untuk Heatmap ISO 2631...")
k3_range = np.linspace(3000, 30000, 20)   # 20 Variasi Kekakuan (N/m)
c3_range = np.linspace(50, 1000, 20)      # 20 Variasi Redaman (N.s/m)

K3, C3 = np.meshgrid(k3_range, c3_range)
A_RMS = np.zeros_like(K3)

for i in range(len(c3_range)):
    for j in range(len(k3_range)):
        _, _, _, a_rms = simulate_3dof(K3[i, j], C3[i, j])
        A_RMS[i, j] = a_rms

plt.figure(figsize=(9, 7))
contour = plt.contourf(K3, C3, A_RMS, levels=20, cmap='viridis_r')
cbar = plt.colorbar(contour)
cbar.set_label('RMS Acceleration $a_{\\text{rms}}$ (m/s²)', rotation=270, labelpad=15)

plt.title('Peta Kontur RMS Acceleration ISO 2631 terhadap Variasi $(k_3, c_3)$')
plt.xlabel('Kekakuan Kursi $k_3$ (N/m)')
plt.ylabel('Koefisien Redaman Kursi $c_3$ (N.s/m)')
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('peta_kontur_iso2631_kursi.png', dpi=300)
print("[SUCCESS] Gambar 2: 'peta_kontur_iso2631_kursi.png' berhasil dibuat!")
