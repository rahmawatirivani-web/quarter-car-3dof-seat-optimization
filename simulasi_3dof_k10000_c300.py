import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==========================================
# 1. PARAMETER SISTEM 3-DOF (Chen et al.)
# ==========================================
m1 = 45.0      # Massa roda (kg)
m2 = 320.0     # Massa sasis/bodi (kg)
m3 = 75.0      # Massa penumpang (kg)

k1 = 190000.0  # Kekakuan ban (N/m)
k2 = 22000.0   # Kekakuan suspensi sasis (N/m)
c2 = 1500.0    # Redaman suspensi sasis (N.s/m)

k3 = 10000.0   # Kekakuan busa kursi (N/m)
c3 = 300.0     # Redaman busa kursi (N.s/m)

d_max = 0.08   # Jarak main maksimum suspensi (m)
k_bump = 5e6   # Kekakuan bump stop (N/m^3)
g = 9.81       # Percepatan gravitasi (m/s^2)

# ==========================================
# 2. PROFIL GANGGUAN JALAN (Speed Bump)
# ==========================================
v_kmh = 40.0
v = v_kmh / 3.6
A = 0.06       # Tinggi bump 6 cm
L = 0.8        # Panjang bump 0.8 m

def road_profile(t):
    x = v * t
    if 0 <= x <= L:
        y = (A / 2) * (1 - np.cos(2 * np.pi * x / L))
        dy_dt = (A * np.pi * v / L) * np.sin(2 * np.pi * x / L)
    else:
        y = 0.0
        dy_dt = 0.0
    return y, dy_dt

# ==========================================
# 3. PERSAMAAN DIFERENSIAL 3-DOF (DEVIASI KESETIMBANGAN)
# ==========================================
def system_ode(t, Y):
    z1, v1, z2, v2, z3, v3 = Y
    y, dy_dt = road_profile(t)
    
    # 1. Defleksi & Gaya Ban (Hanya menahan kompresi)
    # y - z1 adalah deformasi ban terhadap kontur jalan
    F_tire = k1 * (y - z1)
    if F_tire < -m1 * g:  # Syarat Tire Lift-Off (saat gaya ban menolak gaya berat)
        F_tire = -m1 * g
        
    # 2. Gaya Bump Stop
    deflection_susp = z1 - z2
    F_bump = 0.0
    if abs(deflection_susp) > d_max:
        F_bump = k_bump * (abs(deflection_susp) - d_max)**3 * np.sign(deflection_susp)
        
    # 3. Gaya Suspensi Sasis & Kursi (Formulasi Pemulih Stabil)
    F_susp = k2 * (z1 - z2) + c2 * (v1 - v2) + F_bump
    F_seat = k3 * (z2 - z3) + c3 * (v2 - v3)
    
    # Persamaan Diferensial Respon Simpangan (Relative Equilibrium)
    dz1_dt = v1
    dv1_dt = (F_tire - F_susp) / m1
    
    dz2_dt = v2
    dv2_dt = (F_susp - F_seat) / m2
    
    dz3_dt = v3
    dv3_dt = (F_seat) / m3
    
    return [dz1_dt, dv1_dt, dz2_dt, dv2_dt, dz3_dt, dv3_dt]

# ==========================================
# 4. EKSEKUSI INTEGRASI NUMERIK (RK45)
# ==========================================
t_span = (0, 2.0)
t_eval = np.linspace(0, 2.0, 2000)
Y0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

sol = solve_ivp(system_ode, t_span, Y0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-9)

# Ekstraksi Percepatan Penumpang (z3_ddot)
z3_ddot = np.zeros_like(sol.t)
for i, t in enumerate(sol.t):
    z3_ddot[i] = system_ode(t, sol.y[:, i])[5]

a_rms = np.sqrt(np.mean(z3_ddot**2))

# ==========================================
# 5. VISUALISASI & SIMPAN GRAFIK (.PNG)
# ==========================================
plt.figure(figsize=(10, 6))

# Subplot 1: Simpangan Posisi
plt.subplot(2, 1, 1)
road_y = [road_profile(t)[0] for t in sol.t]
plt.plot(sol.t, road_y, 'k--', label='Profil Jalan $y(t)$')
plt.plot(sol.t, sol.y[4], 'r', label='Posisi Penumpang $z_3(t)$')
plt.ylabel('Perpindahan (m)')
plt.title(f'Simulasi Dinamika 3-DOF (Kecepatan = {v_kmh} km/jam)')
plt.grid(True)
plt.legend()

# Subplot 2: Akselerasi Penumpang & Standar ISO 2631
plt.subplot(2, 1, 2)
plt.plot(sol.t, z3_ddot, 'b', label=f'Akselerasi Penumpang $\\ddot{{z}}_3$ (RMS = {a_rms:.2f} m/s²)')
plt.axhline(y=0.315, color='g', linestyle=':', label='Batas Nyaman ISO 2631 (0.315 m/s²)')
plt.xlabel('Waktu (detik)')
plt.ylabel('Percepatan (m/s²)')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig('grafik_simulasi_3dof.png', dpi=300)
print(f"[SUCCESS] Grafik berhasil disempurnakan! Diberi nama 'grafik_simulasi_3dof.png'")
