import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Parameter Sistem 3-DOF (Baseline)
m1, m2, m3 = 45.0, 320.0, 75.0
k1, k2, c2 = 190000.0, 22000.0, 1500.0
k3, c3 = 10000.0, 300.0
d_max, k_bump, g = 0.08, 5e6, 9.81
v = 40.0 / 3.6
A, L = 0.06, 0.8

def road_profile(t):
    x = v * t
    return (A / 2) * (1 - np.cos(2 * np.pi * x / L)) if 0 <= x <= L else 0.0

def system_ode(t, Y):
    z1, v1, z2, v2, z3, v3 = Y
    y = road_profile(t)
    F_tire = max(-m1 * g, k1 * (y - z1))
    deflection = z1 - z2
    F_bump = k_bump * (abs(deflection) - d_max)**3 * np.sign(deflection) if abs(deflection) > d_max else 0.0
    F_susp = k2 * deflection + c2 * (v1 - v2) + F_bump
    F_seat = k3 * (z2 - z3) + c3 * (v2 - v3)
    return [v1, (F_tire - F_susp)/m1, v2, (F_susp - F_seat)/m2, v3, F_seat/m3]

def run_test(rtol_val, atol_val, n_points=2000):
    t_eval = np.linspace(0, 2.0, n_points)
    sol = solve_ivp(system_ode, (0, 2.0), [0.0]*6, t_eval=t_eval, method='RK45', rtol=rtol_val, atol=atol_val)
    z3_ddot = np.array([system_ode(t, sol.y[:, i])[5] for i, t in enumerate(sol.t)])
    a_rms = np.sqrt(np.mean(z3_ddot**2))
    z3_max = np.max(np.abs(sol.y[4]))
    return a_rms, z3_max, sol.nfev

# ==========================================
# BAGIAN A: UJI KONVERGENSI TOLERANSI GALAT
# ==========================================
ref_rms, ref_z3, _ = run_test(1e-10, 1e-13, n_points=2000)

tolerances = [
    (1e-1, 1e-4),
    (1e-2, 1e-5),
    (1e-3, 1e-6),
    (1e-4, 1e-7),
    (1e-6, 1e-9),   # Standar yang digunakan di proyek
    (1e-8, 1e-11),
    (1e-10, 1e-13)  # Solusi Referensi Presisi Tinggi
]

print("=== A. UJI KONVERGENSI TOLERANSI RK45 (REFERENSI rtol=1e-10) ===")
print(f"{'rtol':<10} | {'atol':<10} | {'Eval Fungsi':<12} | {'a_rms (m/s²)':<14} | {'Galat Relatif (%)':<18}")
print("-" * 76)

rtols, rel_errors_tol = [], []
for rtol_v, atol_v in tolerances:
    rms, _, nfev = run_test(rtol_v, atol_v, n_points=2000)
    rel_err = abs(rms - ref_rms) / ref_rms * 100.0
    rtols.append(rtol_v)
    rel_errors_tol.append(max(rel_err, 1e-12))
    print(f"{rtol_v:<10.0e} | {atol_v:<10.0e} | {nfev:<12} | {rms:<14.6f} | {rel_err:<18.6f}")

# ==========================================
# BAGIAN B: UJI DISKRETISASI GRID WAKTU (N_t)
# ==========================================
ref_rms_grid, _, _ = run_test(1e-6, 1e-9, n_points=10000)
grid_points = [30, 50, 100, 250, 500, 1000, 2000, 5000]

print("\n=== B. UJI KONVERGENSI DISKRETISASI WAKTU t_eval (REFERENSI N_t=10000) ===")
print(f"{'Jumlah Titik':<14} | {'dt_eval (s)':<12} | {'a_rms (m/s²)':<14} | {'Galat Relatif (%)':<18} | {'Status'}")
print("-" * 78)

rel_errors_grid = []
for n_pt in grid_points:
    dt_val = 2.0 / (n_pt - 1)
    rms, _, _ = run_test(1e-6, 1e-9, n_points=n_pt)
    rel_err = abs(rms - ref_rms_grid) / ref_rms_grid * 100.0
    rel_errors_grid.append(rel_err)
    status = "Tidak Stabil / Melenceng" if rel_err > 1.0 else "Konvergen Valid"
    print(f"{n_pt:<14} | {dt_val:<12.5f} | {rms:<14.6f} | {rel_err:<18.4f} | {status}")

# ==========================================
# VISUALISASI GRAFIK KONVERGENSI
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

ax1.loglog(rtols[:-1], rel_errors_tol[:-1], 'o-', color='#17365D', linewidth=2)
ax1.axvline(x=1e-6, color='r', linestyle='--', label='Setting Proyek (rtol=1e-6)')
ax1.set_title('Konvergensi Galat Relatif vs Toleransi RK45')
ax1.set_xlabel('Toleransi Relatif (rtol)')
ax1.set_ylabel('Galat Relatif $a_{\\text{rms}}$ (%)')
ax1.invert_xaxis()
ax1.grid(True, which='both', linestyle='--', alpha=0.6)
ax1.legend()

ax2.semilogy(grid_points, rel_errors_grid, 's-', color='#2E8B57', linewidth=2)
ax2.axvline(x=2000, color='r', linestyle='--', label='Setting Proyek ($N_t=2000$)')
ax2.axhline(y=1.0, color='orange', linestyle=':', label='Batas Toleransi Galat 1%')
ax2.set_title('Konvergensi Galat vs Kerapatan Grid Evaluasi ($N_t$)')
ax2.set_xlabel('Jumlah Titik Evaluasi Waktu ($N_t$)')
ax2.set_ylabel('Galat Relatif $a_{\\text{rms}}$ (%)')
ax2.grid(True, which='both', linestyle='--', alpha=0.6)
ax2.legend()

plt.tight_layout()
plt.savefig('grafik_uji_konvergensi.png', dpi=300)
print("\n[SUCCESS] Grafik tersimpan sebagai 'grafik_uji_konvergensi.png'")
