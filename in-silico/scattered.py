import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fftn, ifftn, fftfreq
from scipy.ndimage import label
import time, os, csv

class TSN_InteractionField:
    def __init__(self,
                 nx=64, ny=64, nz=64, dx=1.0, seed=123,
                 use_field=True):
        np.random.seed(seed)
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.dx = dx
        self.Ntot = float(self.nx * self.ny * self.nz)

        # base params
        self.rho = 100.0
        self.rl = 7.3   # baseline interaction param for liquid (will be modified by field)
        self.rs = 10.0  # baseline interaction param for solid (will be modified by field)
        self.w = 0.5

        # kinetics & gradient coefficients
        self.M = 1.0
        self.kappa_X = 0.3
        self.Gamma = 1.0
        self.kappa_eta = 0.3

        # coupling for eta growth in dense regions
        self.coupling_strength = 6.0
        self.X_pref = 0.35

        # baseline concentration
        self.X0 = 0.253

        # noise and spectral cutoff
        self.K_X = 0.10
        self.K_eta = 0.02
        self.k_max = 1.62

        # time stepping
        self.dt = 1e-3
        self.t = 0.0
        self.step = 0

        # thresholds for cluster detection & display
        self.X_th = 0.35
        self.eta_th = 0.25

        # EF setting
        self.use_field = bool(use_field)
        self.E_amp = 10.0         # amplitude (dimensionless)
        self.f_switch = 2.0       # switching frequency (Hz)
        self.f_high = 100.0       # high-frequency carrier in dense segment (Hz)
        self.f_low = 2.0          # low-frequency carrier in disperse segment (Hz) (0 => silent)
        self.duty = 0.5           # fraction of switching period spent in dense segment
        self.mu_elec = 0.5        # effective electrophoretic mobility (CHANGE IF NOT WORKING)
        self.E_dir = (0.0, 0.0, 1.0)  # field direction unit vector

        self.delta_chi = 20.0     # tuneable: try 0.1 .. 50.0 depending on effect strength d

        # init fields and FFT grid
        self._init_fields()
        self._setup_fft()

    # STARTTTTTTTTTTT
    def _init_fields(self):
        self.X = np.random.normal(self.X0, 0.01, (self.nx, self.ny, self.nz)).astype(np.float64)
        self.eta = np.random.normal(0.0, 0.01, (self.nx, self.ny, self.nz)).astype(np.float64)
        self.X += (self.X0 - np.mean(self.X))

    def _setup_fft(self):
        kx = fftfreq(self.nx, self.dx) * 2.0 * np.pi
        ky = fftfreq(self.ny, self.dx) * 2.0 * np.pi
        kz = fftfreq(self.nz, self.dx) * 2.0 * np.pi
        self.kx, self.ky, self.kz = np.meshgrid(kx, ky, kz, indexing='ij')
        self.k2 = self.kx**2 + self.ky**2 + self.kz**2
        self.k4 = self.k2**2
        self.k2[0,0,0] = 1e-12
        self.k_mag = np.sqrt(self.k2)
        self.noise_mask = (self.k_mag <= self.k_max).astype(np.float64)

    # free energies
    def Gm_mix_generic(self, X, chi):
        eps = 1e-12
        Xc = np.clip(X, eps, 1.0 - eps)
        g_mix = (Xc / self.rho) * np.log(Xc) + (1.0 - Xc) * np.log(1.0 - Xc)
        g_int = - chi * Xc * (1.0 - Xc)
        return g_mix + g_int

    def dGm_mix_dX(self, X, chi):
        eps = 1e-12
        Xc = np.clip(X, eps, 1.0 - eps)
        dg_mix = (1.0 / self.rho) * (np.log(Xc) + 1.0) - (np.log(1.0 - Xc) + 1.0)
        dg_int = - chi * (1.0 - 2.0 * Xc)
        return dg_mix + dg_int

    # interpolation funcs
    @staticmethod
    def omega(eta): return eta * (1.0 - eta)
    @staticmethod
    def nu(eta): return eta**2 * (3.0 - 2.0 * eta)
    @staticmethod
    def domega_deta(eta): return 1.0 - 2.0 * eta
    @staticmethod
    def dnu_deta(eta): return 6.0 * eta * (1.0 - eta)

    def functional_derivatives(self, X, eta, E_t=0.0):
        """
        Compute dg/dX and dg/deta with the interaction parameter modified by E_t^2:
            chi_eff = (baseline rl or rs) / rho  + (delta_chi * E_t^2) / rho
        """
        chi_l = (self.rl + self.delta_chi * (E_t**2)) / self.rho
        chi_s = (self.rs + self.delta_chi * (E_t**2)) / self.rho

        dg_dX_l = self.dGm_mix_dX(X, chi_l)
        dg_dX_s = self.dGm_mix_dX(X, chi_s)

        om = self.omega(eta)
        nu = self.nu(eta)

        dg_dX = om * dg_dX_l + nu * (dg_dX_s - dg_dX_l)

        g_l = self.Gm_mix_generic(X, chi_l)
        g_s = self.Gm_mix_generic(X, chi_s)

        dg_deta = self.domega_deta(eta) * (g_l + 0.5 * self.w) + self.dnu_deta(eta) * (g_s - g_l)

        dg_deta += - self.coupling_strength * (X - self.X_pref)

        return dg_dX, dg_deta

    # noice
    def noise_k_spectral(self):
        noiseX_real = np.random.normal(0.0, 1.0, (self.nx, self.ny, self.nz))
        noiseEta_real = np.random.normal(0.0, 1.0, (self.nx, self.ny, self.nz))
        noiseX_real *= np.sqrt(self.K_X * self.dt)
        noiseEta_real *= np.sqrt(self.K_eta * self.dt)
        noiseX_k = fftn(noiseX_real) * self.noise_mask
        noiseEta_k = fftn(noiseEta_real) * self.noise_mask
        noiseX_k[0,0,0] = 0.0 + 0.0j
        return noiseX_k, noiseEta_k

    # ef waveform forming (?)
    def E_field(self, t):
        if not self.use_field:
            return 0.0
        T = 1.0 / float(self.f_switch)
        tau = (t % T) / T
        if tau < self.duty:
            return self.E_amp * np.sin(2.0 * np.pi * self.f_high * t)
        else:
            if self.f_low <= 0.0:
                return 0.0
            return 0.5 * self.E_amp * np.sin(2.0 * np.pi * self.f_low * t)

    # timesteps
    def step_forward(self):
        # field at that time
        E_t = self.E_field(self.t)

        dg_dX, dg_deta = self.functional_derivatives(self.X, self.eta, E_t=E_t)

        #DIELECTERIC COUPLING (didnt work)
        # delta_eps = 0.0
        # if delta_eps != 0.0:
        #     dg_deta += -0.5 * delta_eps * (E_t**2) * self.dnu_deta(self.eta)

        X_k = fftn(self.X)
        eta_k = fftn(self.eta)
        dg_dX_k = fftn(dg_dX)
        dg_deta_k = fftn(dg_deta)

        noiseX_k, noiseEta_k = self.noise_k_spectral()

        denom_X = 1.0 + self.dt * self.M * self.kappa_X * self.k4
        denom_eta = 1.0 + self.dt * self.Gamma * self.kappa_eta * self.k2

        v_scalar = self.mu_elec * E_t * float(self.E_dir[2])  # v_z
        advective_term_k = -1j * (self.kz) * (v_scalar * X_k)

        numerator_X = X_k - self.dt * self.M * (self.k2 * dg_dX_k) + noiseX_k + self.dt * advective_term_k
        X_k_new = numerator_X / denom_X

        eta_k_new = (eta_k - self.dt * self.Gamma * dg_deta_k + noiseEta_k) / denom_eta

        self.X = np.real(ifftn(X_k_new))
        self.eta = np.real(ifftn(eta_k_new))

        self.X = np.clip(self.X, 1e-10, 1.0 - 1e-10)
        meanX = np.mean(self.X)
        if abs(meanX - self.X0) > 1e-15:
            self.X += (self.X0 - meanX)
        self.eta = np.clip(self.eta, 0.0, 1.0)

        self.t += self.dt
        self.step += 1
        return float(E_t)

    # decision code 
    def detect_clusters(self, min_voxels=8):
        liq_mask = (self.X > self.X_th) & (self.eta < self.eta_th)
        cry_mask = (self.X > self.X_th) & (self.eta >= self.eta_th)
        lab_liq, nliq = label(liq_mask)
        lab_cr, ncr = label(cry_mask)
        liq_vols = []
        cry_vols = []
        for i in range(1, nliq+1):
            cnt = np.sum(lab_liq == i)
            if cnt >= min_voxels:
                liq_vols.append(cnt / self.Ntot)
        for i in range(1, ncr+1):
            cnt = np.sum(lab_cr == i)
            if cnt >= min_voxels:
                cry_vols.append(cnt / self.Ntot)
        return {'liq_count': len(liq_vols), 'liq_vols': liq_vols,
                'cry_count': len(cry_vols), 'cry_vols': cry_vols}

    # seeeds
    def seed_center(self, amp=0.12, sigma=3.0):
        rx, ry, rz = np.indices((self.nx, self.ny, self.nz))
        cx, cy, cz = self.nx//2, self.ny//2, self.nz//2
        r2 = (rx - cx)**2 + (ry - cy)**2 + (rz - cz)**2
        bump = amp * np.exp(-r2 / (2.0 * sigma**2))
        self.X += bump
        self.eta += 0.05 * bump
        self.X = np.clip(self.X, 1e-10, 1.0 - 1e-10)
        self.eta = np.clip(self.eta, 0.0, 1.0)

    def run(self, n_steps=2000, save_int=200, out='out', do_seed=True, save_frames=True):
        os.makedirs(out, exist_ok=True)
        if save_frames:
            frame_dir = os.path.join(out, "frames")
            os.makedirs(frame_dir, exist_ok=True)

        if do_seed:
            self.seed_center()

        mid = self.nz // 2
        plt.ion()
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        imX = axs[0].imshow(self.X[:, :, mid].T, origin='lower', cmap='cm.matter', vmin=0.0, vmax=1.0)
        axs[0].set_title("LLPS (X)")
        imEta = axs[1].imshow(self.eta[:, :, mid].T, origin='lower', cmap='Blues', vmin=0.0, vmax=1.0)
        axs[1].set_title("Crystallization (η)")
        plt.tight_layout(); plt.pause(0.05)

        csvpath = os.path.join(out, "stats.csv")
        with open(csvpath, "w", newline="") as fcsv:
            writer = csv.writer(fcsv)
            writer.writerow(["step", "time", "E_t", "mean_X", "mean_eta",
                             "liq_count", "liq_vol", "cry_count", "cry_vol"])
            stats = []
            t0 = time.time()
            for i in range(n_steps):
                E_t = self.step_forward()
                if ((i+1) % save_int == 0) or (i == n_steps - 1):
                    clusters = self.detect_clusters(min_voxels=8)
                    rec = {
                        'step': self.step, 'time': self.t, 'E_t': float(E_t),
                        'mean_X': float(np.mean(self.X)), 'mean_eta': float(np.mean(self.eta)),
                        'liq_count': clusters['liq_count'],
                        'liq_vol': float(sum(clusters['liq_vols']) if clusters['liq_vols'] else 0.0),
                        'cry_count': clusters['cry_count'],
                        'cry_vol': float(sum(clusters['cry_vols']) if clusters['cry_vols'] else 0.0)
                    }
                    stats.append(rec)
                    writer.writerow([rec[k] for k in ["step", "time", "E_t", "mean_X", "mean_eta",
                                                      "liq_count", "liq_vol", "cry_count", "cry_vol"]])
                    print(f"Step {rec['step']} t={rec['time']:.4f} <X>={rec['mean_X']:.4f} <eta>={rec['mean_eta']:.4f} "
                          f"liq:{rec['liq_count']}({rec['liq_vol']:.4f}) cry:{rec['cry_count']}({rec['cry_vol']:.4f}) E={rec['E_t']:.3f}")

                    imX.set_data(self.X[:, :, mid].T)
                    imEta.set_data(self.eta[:, :, mid].T)
                    axs[0].set_title(f"LLPS (X) t={self.t:.3f}")
                    axs[1].set_title(f"Crystallization (η) t={self.t:.3f}")
                    plt.pause(0.05)

                    if save_frames:
                        frame_path = os.path.join(frame_dir, f"frame_{rec['step']:06d}.png")
                        fig.savefig(frame_path, dpi=150)

            elapsed = time.time() - t0
            print("Run finished in %.1f s" % elapsed)
            np.savez_compressed(os.path.join(out, "stats.npz"), stats=stats)

        plt.ioff(); plt.show()
        return stats

def run_comparison():
    NX = 64
    STEPS = 10000
    SAVE_INT = 200

    # Field ON
    sim_on = TSN_InteractionField(nx=NX, ny=NX, nz=NX, use_field=False)
    sim_on.mu_elec = 0.5
    sim_on.E_amp = 10.0
    sim_on.delta_chi = 20.0
    stats_on = sim_on.run(n_steps=STEPS, save_int=SAVE_INT, out='tsn_with_field_3', do_seed=True, save_frames=True)

    # Field OFF (same seed for direct comparison, randomize for actual in silico)
    sim_off = TSN_InteractionField(nx=NX, ny=NX, nz=NX, use_field=False)
    stats_off = sim_off.run(n_steps=STEPS, save_int=SAVE_INT, out='tsn_no_field_3', do_seed=True, save_frames=True)

    times_on = [s['time'] for s in stats_on]
    eta_on = [s['mean_eta'] for s in stats_on]
    cry_on = [s['cry_vol'] for s in stats_on]

    times_off = [s['time'] for s in stats_off]
    eta_off = [s['mean_eta'] for s in stats_off]
    cry_off = [s['cry_vol'] for s in stats_off]

    plt.figure(figsize=(8,4))
    plt.plot(times_on, eta_on, '-o', label='⟨η⟩ (field ON)')
    plt.plot(times_off, eta_off, '-o', label='⟨η⟩ (field OFF)')
    plt.xlabel('time'); plt.ylabel('⟨η⟩'); plt.legend(); plt.grid(True)
    plt.title('Mean order parameter vs time')
    plt.show()

    plt.figure(figsize=(8,4))
    plt.plot(times_on, cry_on, '-o', label='Crystal vol (field ON)')
    plt.plot(times_off, cry_off, '-o', label='Crystal vol (field OFF)')
    plt.xlabel('time'); plt.ylabel('volume fraction'); plt.legend(); plt.grid(True)
    plt.title('Crystal volume vs time')
    plt.show()

if __name__ == "__main__":
    run_comparison()
