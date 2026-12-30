import numpy as np
import agama
import os
import json
import h5py
import matplotlib.pyplot as plt
from pathlib import Path

# --- Constants ---
G_CODE = 43018.7  # (km/s)^2 * kpc / (10^10 Msun)
H_PARAM = 0.7
Om = 0.3
OL = 0.7


class SubhaloFactory:
    def __init__(self, run_dir, sim_params):
        """
        Initialize the factory for a specific simulation run.
        """
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.params = sim_params
        self.pot_total = None
        self.r200 = None
        self.r_minus_2 = None # Store r_{-2} for plotting
        
        # Check if DMO run
        self.is_dmo = self.params.get('f_star', 0.0) <= 0.0
        
        # Save parameters to JSON for future reference
        with open(self.run_dir / "params.json", "w") as f:
            json.dump(sim_params, f, indent=4)

    def _get_virial_params(self, M200, c, z):
        # rho_c = 2.775e-8 * h^2 * E(z)^2  [10^10 Msun / kpc^3]
        Ez_sq = Om * (1 + z)**3 + OL
        rho_c = 2.775e-8 * H_PARAM**2 * Ez_sq
        r200 = (M200 / (200 * rho_c * (4.0/3.0) * np.pi))**(1.0/3.0)
        rs = r200 / c
        return r200, rs

    def _solve_shape_params_analytical(self, c2, s_001):
        """
        Analytically solve for concentration c and inner slope gamma
        using the relations from Jiang et al. 2021 (SatGen).
        """
        S = np.abs(s_001)
        
        # Intermediate variable K derived from substituting (1) into (2)
        K = (np.sqrt(c2) / 1.5) * (0.35 - 0.1 * S)
        
        # Analytical solution for gamma
        if np.abs(1.0 - K) < 1e-5:
            print("Warning: Analytical solver singularity (K~1). Check inputs.")
            gamma = 1.0 # Fallback
        else:
            gamma = (S - 2.0 * K) / (1.0 - K)
            
        # Solve for c using eq (1)
        sqrt_c = np.sqrt(c2) * (2.0 - gamma) / 1.5
        c = sqrt_c**2
        
        return c, gamma

    def _create_dm_potential_anchored(self):
        """
        Create Spheroid potential using SatGen parameterization (c2, s_001).
        Anchors mass such that M(<r200) == M200_target.
        """
        M200_target = self.params['M200']
        
        # Inputs from SatGen parametrization
        c2 = self.params['c2']
        s_001 = self.params['s_001']
        
        # Fixed Profile Parameters for SatGen Dekel-Zhao
        alpha = 0.5   # Transition sharpness
        beta = 3.5    # Outer slope
        
        # 1. Solve for physical parameters (c, gamma) analytically
        c_halo, inner_slope = self._solve_shape_params_analytical(c2, s_001)
        
        print(f"[Profile] Input: c2={c2}, s_0.01={s_001}")

        # Get Physical Radius
        z = self.params.get('redshift', 0.0)
        r200, rs = self._get_virial_params(M200_target, c_halo, z)
        self.r200 = r200
        print(f"[Profile] Solved: c={c_halo:.4f}, gamma={inner_slope:.4f}, r200={r200:.4f} kpc, rs={rs:.4f} kpc")
        print(f"Suggest softening ~ {0.01*rs:.4f} kpc for this subhalo.")
        
        # Store r_{-2} for plotting: r_{-2} = r_vir / c2
        self.r_minus_2 = r200 / c2
        
        # 2. Truncation Radius
        rt = 2 * r200
    
        # 3. Dummy Potential for Anchoring
        pot_dummy = agama.Potential(
            type='Spheroid',
            mass=1.0,
            scaleRadius=rs,
            gamma=inner_slope,
            beta=beta,
            alpha=alpha,
            outerCutoffRadius=rt,
            cutoffStrength=2.0
        )
    
        # 4. Calculate Anchor Factor
        mass_enclosed_dummy = pot_dummy.enclosedMass(r200)
        required_total_mass = M200_target / mass_enclosed_dummy
    
        print(f"[Anchor] Target M200: {M200_target:.4e}")
        print(f"[Anchor] Dummy M(<r200): {mass_enclosed_dummy:.4f}")
        print(f"[Anchor] Required Input Total Mass: {required_total_mass:.4e}")
    
        # 5. Final Potential
        pot_final = agama.Potential(
            type='Spheroid',
            mass=required_total_mass,
            scaleRadius=rs,
            gamma=inner_slope,
            beta=beta,
            alpha=alpha,
            outerCutoffRadius=rt,
            cutoffStrength=2.0
        )
    
        # Verify
        real_m200 = pot_final.enclosedMass(r200)
        print(f"[Verify] Final Potential M(<r200): {real_m200:.4e}")
        return pot_final

    def _create_star_potential(self):
        M_star = self.params['M200'] * self.params['f_star']
        Re_star = self.params['Re_Rvir'] * self.r200
        
        print(f"[Physics] M_star={M_star:.2e}, Re={Re_star:.3f} (n={self.params['n_sersic']})")
        
        pot_star = agama.Potential(
            type='Sersic',
            mass=M_star,
            scaleRadius=Re_star,
            sersicIndex=self.params['n_sersic'],
            axisRatioY=1.0,
            axisRatioZ=1.0
        )
        return pot_star

    def generate_particles(self):
        """
        Sample particles with STRICTLY EQUAL MASS and ENERGY CUT.
        """
        print("--- Generating Potentials ---")
        pot_dm = self._create_dm_potential_anchored()
        
        # 1. 计算全局统一的粒子质量 m_particle
        # 获取基准分辨率 (默认 1e5)，代表 M200 对应的粒子数
        N_target_M200 = int(self.params.get('N_target_M200', 100000))
        M200 = self.params['M200']
        m_particle = M200 / float(N_target_M200)
        print(f"[Resolution] Target m_particle = {m_particle:.6e} (10^10 Msun)")

        if self.is_dmo:
            self.pot_total = pot_dm
            print("--- DMO Run: No Stellar Potential ---")
        else:
            pot_star = self._create_star_potential()
            self.pot_total = agama.Potential(pot_dm, pot_star)
            
        # --- Energy Cut Setup ---
        rt = 2.0 * self.r200
        r_cut = 5.0 * rt
        xyz_cut = np.array([[r_cut, 0.0, 0.0]])
        E_cut = self.pot_total.potential(xyz_cut)[0]
        print(f"[Energy Cut] Enforcing E < {E_cut:.6e} (Equivalent to apocenter < {r_cut:.2f} kpc)")

        def sample_with_ecut(df, N_target, name):
            if N_target <= 0:
                return np.empty((0, 6)), np.empty(0)
            
            xv_list = []
            N_accepted = 0
            N_to_sample = int(N_target * 1.1) 
            galaxy_model = agama.GalaxyModel(self.pot_total, df, agama.ActionFinder(self.pot_total))
            
            while N_accepted < N_target:
                xv, _ = galaxy_model.sample(N_to_sample)
                
                pos = xv[:, 0:3]
                vel = xv[:, 3:6]
                Phi = self.pot_total.potential(pos)
                K = 0.5 * np.sum(vel**2, axis=1)
                E = K + Phi
                
                mask = E < E_cut
                n_valid = np.sum(mask)
                
                if n_valid > 0:
                    xv_list.append(xv[mask])
                    N_accepted += n_valid
                
                if N_accepted < N_target:
                    rejected = len(mask) - n_valid
                    N_to_sample = int((N_target - N_accepted) * 1.2) + 100
                    
            xv_final = np.vstack(xv_list)[:N_target]
            
            # --- 关键：强制赋予相等的 m_particle ---
            m_final = np.full(N_target, m_particle)
            return xv_final, m_final

        # --- Sample DM ---
        # 自适应计算需要多少个 DM 粒子来填满整个势场
        M_tot_dm = pot_dm.totalMass()
        N_dm = int(round(M_tot_dm / m_particle))
        print(f"--- Sampling DM ({N_dm} particles for total mass {M_tot_dm:.4e}) ---")
        
        df_dm = agama.DistributionFunction(type='quasispherical', density=pot_dm, potential=self.pot_total)
        xv_dm, m_dm = sample_with_ecut(df_dm, N_dm, "DM")
        
        v_scale = np.sqrt(G_CODE)
        xv_dm[:, 3:6] *= v_scale
        data_dm = np.column_stack([xv_dm, m_dm])

        # --- Sample Stars ---
        if self.is_dmo:
            data_star = np.array([])
            data_all = data_dm
            N_star = 0
        else:
            M_tot_star = pot_star.totalMass()
            N_star = int(round(M_tot_star / m_particle))
            print(f"--- Sampling Stars ({N_star} particles for total mass {M_tot_star:.4e}) ---")
            
            df_star = agama.DistributionFunction(type='quasispherical', density=pot_star, potential=self.pot_total)
            xv_star, m_star = sample_with_ecut(df_star, N_star, "Stars")
            
            xv_star[:, 3:6] *= v_scale
            data_star = np.column_stack([xv_star, m_star])
            data_all = np.vstack([data_dm, data_star])

        # 更新 params.json，记录实际生成的粒子数 (为了向下兼容你的隔离测试脚本)
        self.params['N_dm_actual'] = N_dm
        self.params['N_star_actual'] = N_star
        with open(self.run_dir / "params.json", "w") as f:
            json.dump(self.params, f, indent=4)

        # Save Raw NPY
        npy_path = self.run_dir / "particles_raw.npy"
        np.save(npy_path, data_all)
        print(f"Saved raw particles to {npy_path}")
        
        return data_dm, data_star

    def _calculate_orbit_velocity(self, r_apo, r_peri, M200_host, c_host):
        # 1. Prepare NFW parameters
        rho_c = 2.775e-8 * H_PARAM**2
        r200 = (M200_host / (200 * rho_c * (4.0/3.0) * np.pi))**(1.0/3.0)
        rs = r200 / c_host
        fc = np.log(1.0 + c_host) - c_host / (1.0 + c_host)

        # 2. Check if it is a circular orbit (within tolerance)
        if np.abs(r_apo - r_peri) < 1e-4 * r_apo:
            print(f"[Orbit] Detected circular orbit at R={r_apo:.2f} kpc")
            x = r_apo / rs
            fx = np.log(1.0 + x) - x / (1.0 + x)
            m_enc = M200_host * (fx / fc)
            return np.sqrt(G_CODE * m_enc / r_apo)

        # 3. Eccentric Orbit Calculation
        A = G_CODE * M200_host / fc
        
        def get_phi(r):
            return - (A / r) * np.log(1.0 + r / rs)

        phi_a = get_phi(r_apo)
        phi_p = get_phi(r_peri)
        
        numerator = 2 * (phi_a - phi_p)
        denominator = (r_apo / r_peri)**2 - 1.0
        
        if denominator == 0: return 0.0
        v_apo_sq = numerator / denominator
        if v_apo_sq < 0:
            raise ValueError(f"Orbit calc error: v^2 < 0. Check R_apo >= R_peri.")
            
        return np.sqrt(v_apo_sq)

    def create_gadget_ic(self, data_dm, data_star):
        """
        Apply orbit, prune outliers, and write HDF5.
        """
        r_cut = 200.0 # Fixed pruning radius
        
        def prune(data, r_max):
            if len(data) == 0: return data
            r2 = np.sum(data[:, :3]**2, axis=1)
            return data[r2 < r_max**2]

        print("--- Pruning & Applying Orbit ---")
        dm_clean = prune(data_dm, r_cut)
        star_clean = prune(data_star, r_cut)
        
        v_orbit = self._calculate_orbit_velocity(
            self.params['R_apo'], 
            self.params['R_peri'], 
            self.params['Host_M200'], 
            self.params['Host_c']
        )
        print(f"Orbit V_apo = {v_orbit:.2f} km/s")

        R_apo = self.params['R_apo']
        
        dm_clean[:, 1] += R_apo     # y += R
        dm_clean[:, 3] += v_orbit   # vx += V
        
        if not self.is_dmo:
            star_clean[:, 1] += R_apo
            star_clean[:, 3] += v_orbit

        # Write HDF5
        hdf5_path = self.run_dir / "ics.hdf5"
        print(f"Writing HDF5 to {hdf5_path}")
        
        with h5py.File(hdf5_path, 'w') as f:
            h = f.create_group("Header")
            h.attrs['BoxSize'] = 0.0
            h.attrs['Time'] = 0.0
            h.attrs['HubbleParam'] = 1.0
            h.attrs['Redshift'] = 0.0
            h.attrs['Omega0'] = 0.0
            h.attrs['OmegaLambda'] = 0.0
            num_stars = len(star_clean) if not self.is_dmo else 0
            h.attrs['NumPart_ThisFile'] = np.array([0, len(dm_clean), 0, 0, num_stars, 0], dtype=np.int32)
            h.attrs['NumPart_Total'] = h.attrs['NumPart_ThisFile'].astype(np.uint32)
            h.attrs['MassTable'] = np.zeros(6) 
            h.attrs['NumFilesPerSnapshot'] = 1
            h.attrs['Flag_Sfr'] = 0
            h.attrs['Flag_Cooling'] = 0
            h.attrs['Flag_Feedback'] = 0

            p1 = f.create_group("PartType1")
            p1.create_dataset("Coordinates", data=dm_clean[:, :3], dtype=np.float32)
            p1.create_dataset("Velocities", data=dm_clean[:, 3:6], dtype=np.float32)
            p1.create_dataset("ParticleIDs", data=np.arange(1, len(dm_clean)+1, dtype=np.uint32))
            p1.create_dataset("Masses", data=dm_clean[:, 6], dtype=np.float32)
            
            if not self.is_dmo and len(star_clean) > 0:
                p4 = f.create_group("PartType4")
                p4.create_dataset("Coordinates", data=star_clean[:, :3], dtype=np.float32)
                p4.create_dataset("Velocities", data=star_clean[:, 3:6], dtype=np.float32)
                p4.create_dataset("ParticleIDs", data=np.arange(len(dm_clean)+1, len(dm_clean)+len(star_clean)+1, dtype=np.uint32))
                p4.create_dataset("Masses", data=star_clean[:, 6], dtype=np.float32)

    def check_profile(self, data_dm, data_star):
        print("--- Plotting Profile ---")
        
        print("... Calculating theoretical profiles ...")
        pot_dm_theo = self._create_dm_potential_anchored()
        
        r_min, r_max = 5e-3, 50.0
        r_grid = np.logspace(np.log10(r_min), np.log10(r_max), 200)
        xyz = np.column_stack((r_grid, np.zeros_like(r_grid), np.zeros_like(r_grid)))
        rho_dm_theo = pot_dm_theo.density(xyz)
        
        if not self.is_dmo:
            pot_star_theo = self._create_star_potential()
            rho_star_theo = pot_star_theo.density(xyz)
        
        def compute_rho(data):
            pos = data[:, :3]
            mass = data[:, 6]
            r = np.linalg.norm(pos, axis=1)
            bins = np.logspace(np.log10(r_min), np.log10(r_max), 30)
            hist, _ = np.histogram(r, bins=bins, weights=mass)
            vol = 4/3 * np.pi * (bins[1:]**3 - bins[:-1]**3)
            return np.sqrt(bins[1:]*bins[:-1]), hist/vol

        r_dm, rho_dm = compute_rho(data_dm)
        
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.loglog(r_dm, rho_dm, 'k.', ms=8, alpha=0.6, label='DM (Particles)')
        ax.loglog(r_grid, rho_dm_theo, 'k-', lw=2, alpha=0.8, label='DM (Theory: Dekel-Zhao)')
        
        if not self.is_dmo and len(data_star) > 0:
            r_st, rho_st = compute_rho(data_star)
            ax.loglog(r_st, rho_st, 'r.', ms=8, alpha=0.6, label='Stars (Particles)')
            ax.loglog(r_grid, rho_star_theo, 'r-', lw=2, alpha=0.8, label='Stars (Theory: Sersic)')
            r_eff = self.r200 * self.params['Re_Rvir']
            ax.axvline(r_eff, color='red', ls='-.', lw=1.5, alpha=0.8, label=r'$R_{eff}$ (Stellar)')
            
        ax.axvline(self.r200, color='gray', ls='-', lw=1.5, alpha=0.5, label=r'$R_{200}$')
        if hasattr(self, 'r_minus_2') and self.r_minus_2:
            ax.axvline(self.r_minus_2, color='blue', ls=':', lw=1.5, alpha=0.8, label=r'$r_{-2}$')
            
        ax.set_xlabel(r'$r$ [kpc]', fontsize=14)
        ax.set_ylabel(r'$\rho(r)$ [$10^{10} M_\odot / \rm{kpc}^3$]', fontsize=14)
        ax.legend(fontsize=12, loc='best')
        title_suffix = " (DMO)" if self.is_dmo else ""
        ax.set_title(f"Profile Check: {self.run_dir.name}{title_suffix}\n(Solid=Theory, Dots=Sampled)", fontsize=14)
        ax.grid(True, which='both', ls='--', alpha=0.3)
        ax.set_xlim(r_min, r_max)
        ax.set_ylim(1e-8, 1e-1)
        
        plot_path = self.run_dir / "density_check.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Plot saved to {plot_path}")

if __name__ == "__main__":
    
    # Test DMO by setting f_star=0.0
    params = {
        'M200': 1e0,           
        'c2': 15.0,             
        's_001': 1.,          
        'f_star': 0.0,    # Setting this to 0 will now trigger DMO logic
        'Re_Rvir': 0.04,
        'n_sersic': 1,
        'N_dm': 1e6,
        'N_star': 1e4,
        'Host_M200': 100.0,    
        'Host_c': 10.0,
        'R_apo': 200.0,
        'R_peri': 200.0,
        'redshift': 0
    }

    run_name = "Sim_015_DMO_Test"
    base_output_dir = os.path.dirname(os.path.abspath(__file__)) 
    
    sim_dir = os.path.join(base_output_dir, run_name)
    factory = SubhaloFactory(sim_dir, params)
    
    dm_data, star_data = factory.generate_particles()
    factory.check_profile(dm_data, star_data)
    factory.create_gadget_ic(dm_data, star_data)
    
    print("\nAll tasks completed successfully.")