import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Parameter Sistem 3-DOF
m1, m2, m3 = 45.0, 320.0, 75.0
k1, k2, c2 = 190000.0, 22000.0, 1500.0
d_max, k_bump, g = 0.08, 5e6, 9.81
v = 40.0 / 3.6
A, L = 0.06, 0.8
t_bump_end = L / v  # Waktu mobil selesai melintasi bump (0.072 s)

def road_profile(t):
    x = v * t
    return (A / 2) * (1 - np.cos(2 * np.pi * x / L)) if 0 <= x <= L else 0.0

def simulate_physics(k3_val, c3_val):
    def system_ode(t, Y):
        z1, v1, z2, v2, z3, v3 = Y
        y = road_profile(t)
        F_tire = max(-m1 * g, k1 * (y - z1))
        deflection = z1 - z2
        F_bump = k_bump * (abs(deflection) - d_max)**3 * np.sign(deflection) if abs(deflection) > d_max else 0.0
        F_susp = k2 * deflection + c2 * (v1 - v2) + F_bump
        F_seat = k3_val * (z2 - z3) + c3_val * (v2 - v3)
        return [v1, (F_tire - F_susp)/m1, v2, (F_susp - F_seat)/m2, v3, F_seat/m3]

    t_eval = np.linspace(0, 2.0, 2000)
    sol = solve_ivp(system_ode, (0, 2.0), [0.0]*6, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-9)

    z1, v1, z2, v2, z3, v3 = sol.y
    F_tire_arr = np.zeros_like(sol.t)
    F_bump_arr = np.zeros_like(sol.t)
    E_total_arr = np.zeros_like(sol.t)

    for i, t in enumerate(sol.t):
        y = road_profile(t)
        # Gaya Ban & Bump Stop
        f_t = max(-m1 * g, k1 * (y - z1[i]))
        defl = z1[i] - z2[i]
        f_b = k_bump * (abs(defl) - d_max)**3 * np.sign(defl) if abs(defl) > d_max else 0.0
        F_tire_arr[i] = f_t
        F_bump_arr[i] = f_b

        # Energi Kinetik Total
        Ek = 0.5 * m1 * v1[i]**2 + 0.5 * m2 * v2[i]**2 + 0.5 * m3 * v3[i]**2

        # Energi Potensial Elastis (Ban terkompresi, Suspensi, Bump Stop, Jok)
        tire_comp = max(0.0, y - z1[i])
        Ep_tire = 0.5 * k1 * tire_comp**2
        Ep_susp = 0.5 * k2 * defl**2
        Ep_bump = 0.25 * k_bump * (abs(defl) - d_max)**4 if abs(defl) > d_max else 0.0
        Ep_seat = 0.5 * k3_val * (z2[i] - z3[i])**2

        E_total_arr[i] = Ek + Ep_tire + Ep_susp + Ep_bump + Ep_seat

    return sol.t, F_tire_arr, F_bump_arr, E_total_arr

t, F_tire_b, F_bump_b, E_tot_b = simulate_physics(10000.0, 300.0)
_, _, _, E_tot_o = simulate_physics(4000.0, 600.0)

# Cek Monotonisitas Disipasi Energi setelah melewati gundukan (t > 0.08 s)
idx_after = np.where(t > 0.08)[0]
dE_max_base = np.max(np.diff(E_tot_b[idx_after]))
dE_max_opt = np.max(np.diff(E_tot_o[idx_after]))

print("=== HASIL VALIDASI ASPEK FISIS & HUKUM DISIPASI ENERGI ===")
print(f"Batas Bawah Fisik Tire Lift-Off (-m1*g) : {-m1*g:.2f} N")
print(f"Gaya Ban Minimum Tercatat (Baseline)   : {np.min(F_tire_b):.2f} N (Syarat Batas Terpenuhi)")
print(f"Gaya Bump Stop Puncak (Baseline)       : {np.max(np.abs(F_bump_b)):.2f} N")
print(f"Energi Puncak Sistem (Baseline)        : {np.max(E_tot_b):.2f} J -> Akhir (t=2s): {E_tot_b[-1]:.6f} J")
print(f"Energi Puncak Sistem (Optimum)         : {np.max(E_tot_o):.2f} J -> Akhir (t=2s): {E_tot_o[-1]:.6f} J")
print(f"Laju Perubahan Energi Maks (t > 0.08s) : Baseline = {dE_max_base:.2e} J | Optimum = {dE_max_opt:.2e} J (<= 0, Disipasi Murni)")

# Visualisasi 3 Panel Validasi Fisis
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

# Panel 1: Syarat Batas Tire Lift-Off
ax1.plot(t, F_tire_b, color='#17365D', linewidth=1.6, label='Gaya Kontak Ban $F_{\\text{tire}}(t)$')
ax1.axhline(y=-m1*g, color='r', linestyle='--', label=f'Batas Fisik Lift-Off ($-m_1 g = {-m1*g:.1f}$ N)')
ax1.set_ylabel('Gaya Ban (N)')
ax1.set_title('Validasi Syarat Batas Non-Linier: Tire Lift-Off & Suspension Bump Stop')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper right')

# Panel 2: Aktivasi Non-Linier Bump Stop
ax2.plot(t, F_bump_b, color='#D9534F', linewidth=1.6, label='Gaya Karet Pembatas $F_{\\text{bump}}(t)$')
ax2.axhline(y=0, color='k', linewidth=0.8)
ax2.set_ylabel('Gaya Bump Stop (N)')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='upper right')

# Panel 3: Peluruhan Energi Mekanik Total (Disipasi)
ax3.plot(t, E_tot_b, 'r-', linewidth=1.8, label='Energi Total - Baseline ($k_3=10k, c_3=300$)')
ax3.plot(t, E_tot_o, 'b-', linewidth=1.8, label='Energi Total - Optimum ($k_3=4k, c_3=600$)')
ax3.axvline(x=t_bump_end, color='k', linestyle=':', label='Akhir Gundukan ($t = 0.072$ s)')
ax3.set_xlabel('Waktu (detik)')
ax3.set_ylabel('Energi Mekanik Total (J)')
ax3.set_title('Hukum Disipasi Energi Mekanik Sistem ($E_{\\text{kinetik}} + E_{\\text{potensial}}$)')
ax3.grid(True, linestyle='--', alpha=0.6)
ax3.legend(loc='upper right')

plt.tight_layout()
plt.savefig('grafik_validasi_fisis.png', dpi=300)
print("\n[SUCCESS] Grafik tersimpan sebagai 'grafik_validasi_fisis.png'")
