import os
import h5py
import numpy as np
import argparse

# --- Constants ---
G_CODE = 43018.7  # (km/s)^2 * kpc / (10^10 Msun)
H_PARAM = 0.7
RHO_C_Z0 = 2.775e-8 * H_PARAM**2
TARGET_DENSITY = 200.0 * RHO_C_Z0

MIN_PARTICLES = 50
N_SNAPS = 1001

# --- Mock observation thresholds ---
MOCK_MIN_STAR     = 20   # bound star particles required to attempt Wolf
MOCK_MIN_DM       = 10   # bound DM particles required for M_DM(<Re)
MOCK_MIN_APERTURE = 10   # aperture stars (R2D < Re) required per projection

# (los_index, [proj-plane indices]) for x, y, z lines of sight
_LOS_AXES = [(0, [1, 2]), (1, [0, 2]), (2, [0, 1])]


class SubhaloPropertyExtractor:
    def __init__(self, sim_id, base_dir=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))):
        sim_id_str = str(sim_id)
        if sim_id_str.startswith("Sim_"):
            sim_name = sim_id_str
        else:
            sim_name = f"Sim_{sim_id_str.zfill(4)}"
        self.sim_dir = os.path.join(base_dir, sim_name)
        self.ics_path = os.path.join(self.sim_dir, "ics.hdf5")
        self.snap_dir = os.path.join(self.sim_dir, "snapshots")
        self.subcat_dir = os.path.join(self.sim_dir, "subcat")

        if not os.path.exists(self.sim_dir):
            raise FileNotFoundError(f"Simulation directory {self.sim_dir} not found.")

        self._load_ic_info()

        # Pre-allocated 1001-length arrays for computed properties (NaN = not processed)
        nan = np.full(N_SNAPS, np.nan, dtype=np.float32)
        self.results = {
            'Star_Rhalf_3D':     nan.copy(), 'Star_Rhalf_2D':    nan.copy(),
            'Star_Mhalf_3D':     nan.copy(), 'Star_Mhalf_2D':    nan.copy(),
            'Star_Sigma_2D':     nan.copy(),
            'Excl_R200c':        nan.copy(), 'Excl_Mtot_200c':   nan.copy(),
            'Excl_Mdm_200c':     nan.copy(), 'Excl_Mstar_200c':  nan.copy(),
            'Incl_R200c':        nan.copy(), 'Incl_Mtot_200c':   nan.copy(),
            'Incl_Mdm_200c':     nan.copy(), 'Incl_Mstar_200c':  nan.copy(),
            'Bound_DM_Rmax':     nan.copy(), 'Bound_DM_Vmax':    nan.copy(),
            'Bound_DM_SigmaV':   nan.copy(),
            'Bound_Star_Rmax':   nan.copy(), 'Bound_Star_Vmax':  nan.copy(),
            'Bound_Star_SigmaV': nan.copy(),
        }

        # HBT raw Subhalos[0] fields, discovered from first available SubSnap
        self.hbt_results = {}
        self.hbt_field_dtype = {}
        self.mbound_0 = np.nan  # snap-0 total bound mass (code units), for f_bound
        self._init_hbt_fields()

        # Mock observation (Wolf 2010 estimator) fields — all length 1001
        self.mock_results = {
            'f_bound':           nan.copy(),
            'mbound':            nan.copy(),
            'mstar_bound':       nan.copy(),
            'mstar_over_mbound': nan.copy(),
            'n_proj':            np.full(N_SNAPS, -1, dtype=np.int32),
            'Re_mean':           nan.copy(), 'Re_std':           nan.copy(),
            'sigma_los_mean':    nan.copy(), 'sigma_los_std':    nan.copy(),
            'M_dyn_mean':        nan.copy(), 'M_dyn_std':        nan.copy(),
            'M_star_Re_mean':    nan.copy(),
            'M_DM_Re_mean':      nan.copy(),
            'f_DM_true_Re':      nan.copy(),
            'f_star_inferred':   nan.copy(),
        }

    def _load_ic_info(self):
        with h5py.File(self.ics_path, 'r') as f:
            num_part = f['Header'].attrs['NumPart_Total']
            self.n_dm   = num_part[1]
            self.n_star = num_part[4]
        self.is_dmo = (self.n_star == 0)

    def _init_hbt_fields(self):
        """Peek at the first available SubSnap to discover compound field shapes.
        Also reads mbound_0 from SubSnap_000 if it exists."""
        # Try to read mbound_0 from snap 0 specifically
        sub0 = os.path.join(self.subcat_dir, 'SubSnap_000.hdf5')
        if os.path.exists(sub0):
            try:
                with h5py.File(sub0, 'r') as f:
                    if 'Subhalos' in f and len(f['Subhalos']) > 0:
                        self.mbound_0 = float(f['Subhalos'][0]['Mbound'])
            except Exception:
                pass

        # Discover field structure from first available SubSnap
        for i in range(N_SNAPS):
            sub_path = os.path.join(self.subcat_dir, f'SubSnap_{i:03d}.hdf5')
            if not os.path.exists(sub_path):
                continue
            try:
                with h5py.File(sub_path, 'r') as f:
                    if 'Subhalos' not in f or len(f['Subhalos']) == 0:
                        continue
                    compound_dtype = f['Subhalos'].dtype
                    for name in compound_dtype.names:
                        field_dt  = compound_dtype[name]
                        sub_shape = field_dt.shape
                        if np.issubdtype(field_dt.base, np.integer):
                            np_dtype, fill_val = np.int32, -1
                        else:
                            np_dtype, fill_val = np.float32, np.nan
                        self.hbt_results[name] = np.full(
                            (N_SNAPS,) + sub_shape, fill_val, dtype=np_dtype)
                        self.hbt_field_dtype[name] = np_dtype
                    return
            except Exception:
                continue

    def _get_fast_indices(self, snapshot_ids, target_ids):
        if len(snapshot_ids) == 0 or len(target_ids) == 0:
            return np.array([], dtype=int)
        max_id = max(np.max(snapshot_ids), np.max(target_ids))
        idx_map = np.full(max_id + 1, -1, dtype=int)
        idx_map[snapshot_ids] = np.arange(len(snapshot_ids))
        valid_mask = target_ids <= max_id
        valid_targets = target_ids[valid_mask]
        indices = idx_map[valid_targets]
        return indices[indices != -1]

    def compute_r200c_and_masses(self, r, m, is_star):
        if len(r) < MIN_PARTICLES:
            return np.nan, np.nan, np.nan, np.nan
        sort_idx = np.argsort(r)
        r_s = r[sort_idx]; m_s = m[sort_idx]; is_star_s = is_star[sort_idx]
        cum_m    = np.cumsum(m_s)
        cum_star = np.cumsum(m_s * is_star_s)
        cum_dm   = cum_m - cum_star
        mask = r_s > 1e-5
        r_mask = r_s[mask]
        rho = cum_m[mask] / ((4.0 / 3.0) * np.pi * r_mask**3)
        valid_idx = np.where(rho >= TARGET_DENSITY)[0]
        if len(valid_idx) == 0:
            return 0.0, 0.0, 0.0, 0.0
        last_idx = valid_idx[-1]
        real_idx = np.where(mask)[0][last_idx]
        return r_s[real_idx], cum_m[real_idx], cum_dm[real_idx], cum_star[real_idx]

    def compute_half_radii(self, r3d, r2d, m):
        if len(m) < MIN_PARTICLES:
            return np.nan, np.nan, np.nan, np.nan
        tot_m    = np.sum(m)
        target_m = tot_m / 2.0
        sort_3d  = np.argsort(r3d)
        cum_m_3d = np.cumsum(m[sort_3d])
        idx_3d   = min(np.searchsorted(cum_m_3d, target_m), len(r3d) - 1)
        r_half_3d = r3d[sort_3d][idx_3d]; m_encl_3d = cum_m_3d[idx_3d]
        sort_2d  = np.argsort(r2d)
        cum_m_2d = np.cumsum(m[sort_2d])
        idx_2d   = min(np.searchsorted(cum_m_2d, target_m), len(r2d) - 1)
        r_half_2d = r2d[sort_2d][idx_2d]; m_encl_2d = cum_m_2d[idx_2d]
        return r_half_3d, r_half_2d, m_encl_3d, m_encl_2d

    def compute_kinematics(self, r, m, v):
        if len(m) < MIN_PARTICLES:
            return np.nan, np.nan, np.nan
        sort_idx = np.argsort(r)
        r_s = r[sort_idx]; m_s = m[sort_idx]
        cum_m = np.cumsum(m_s)
        mask = r_s > 1e-5
        if not np.any(mask):
            return 0.0, 0.0, 0.0
        r_m = r_s[mask]; M_m = cum_m[mask]
        V_c  = np.sqrt(G_CODE * M_m / r_m)
        max_idx = np.argmax(V_c)
        vmax = V_c[max_idx]; rmax = r_m[max_idx]
        sigma_v = np.sqrt((np.var(v[:, 0]) + np.var(v[:, 1]) + np.var(v[:, 2])) / 3.0)
        return rmax, vmax, sigma_v

    def compute_wolf_mock(self, b_pos_dm, b_m_dm, b_pos_star, b_vel_star, b_m_star):
        """Wolf (2010) mock observation of bound stars along x, y, z lines of sight.

        Returns a dict of scalar results averaged over valid projections, or None
        if minimum particle counts are not met.  All masses in code units (10^10 Msun),
        distances in kpc, velocities in km/s.
        """
        if len(b_m_star) < MOCK_MIN_STAR or len(b_m_dm) < MOCK_MIN_DM:
            return None

        r_dm   = np.linalg.norm(b_pos_dm,   axis=1)
        r_star = np.linalg.norm(b_pos_star, axis=1)

        Re_list = []; sigma_list = []; Mdyn_list = []
        Mstar_Re_list = []; MDM_Re_list = []

        for los_idx, proj_idx in _LOS_AXES:
            # projected radius for each star in this plane
            R2d = np.linalg.norm(b_pos_star[:, proj_idx], axis=1)

            # projected half-mass radius Re
            order = np.argsort(R2d)
            m_c = np.cumsum(b_m_star[order])
            Re  = float(np.interp(0.5 * m_c[-1], m_c, R2d[order]))

            ap  = R2d < Re
            n_ap = int(np.count_nonzero(ap))
            if n_ap < MOCK_MIN_APERTURE:
                continue

            # mass-weighted LOS velocity dispersion (aperture stars, own mean subtracted)
            vlos = b_vel_star[ap, los_idx]
            w    = b_m_star[ap]
            sw   = w.sum()
            v_mean   = np.sum(w * vlos) / sw
            var_los  = np.sum(w * (vlos - v_mean)**2) / sw
            sigma_los = float(np.sqrt(max(var_los, 0.0)))

            # Wolf (2010): M_1/2 = 4 sigma_los^2 Re / G  (code units)
            M_dyn     = 4.0 * sigma_los**2 * Re / G_CODE
            M_star_Re = float(np.sum(b_m_star[r_star < Re]))
            M_DM_Re   = float(np.sum(b_m_dm[r_dm   < Re]))

            Re_list.append(Re); sigma_list.append(sigma_los)
            Mdyn_list.append(M_dyn)
            Mstar_Re_list.append(M_star_Re); MDM_Re_list.append(M_DM_Re)

        if not Re_list:
            return {'n_proj': 0}  # attempted but all projections failed aperture cut

        Re_v      = np.array(Re_list)
        sigma_v   = np.array(sigma_list)
        Mdyn_v    = np.array(Mdyn_list)
        Mstar_Re_v = np.array(Mstar_Re_list)
        MDM_Re_v   = np.array(MDM_Re_list)

        Mdyn_mean    = float(Mdyn_v.mean())
        Mstar_Re_mean = float(Mstar_Re_v.mean())
        MDM_Re_mean  = float(MDM_Re_v.mean())
        denom_fdm    = MDM_Re_mean + Mstar_Re_mean

        return dict(
            n_proj          = len(Re_list),
            Re_mean         = float(Re_v.mean()),
            Re_std          = float(Re_v.std()),
            sigma_los_mean  = float(sigma_v.mean()),
            sigma_los_std   = float(sigma_v.std()),
            M_dyn_mean      = Mdyn_mean,
            M_dyn_std       = float(Mdyn_v.std()),
            M_star_Re_mean  = Mstar_Re_mean,
            M_DM_Re_mean    = MDM_Re_mean,
            f_DM_true_Re    = MDM_Re_mean / denom_fdm if denom_fdm > 0 else np.nan,
            f_star_inferred = Mstar_Re_mean / Mdyn_mean if Mdyn_mean > 0 else np.nan,
        )

    def process_snapshot(self, snap_num):
        snap_path = os.path.join(self.snap_dir, f'snap_{snap_num:03d}.hdf5')
        sub_path  = os.path.join(self.subcat_dir, f'SubSnap_{snap_num:03d}.hdf5')

        if not os.path.exists(snap_path) or not os.path.exists(sub_path):
            return False

        try:
            with h5py.File(sub_path, 'r') as f_sub:
                if 'Subhalos' not in f_sub or len(f_sub['Subhalos']) == 0:
                    return False
                subhalo    = f_sub['Subhalos'][0]
                center_pos = subhalo['ComovingMostBoundPosition']
                center_vel = subhalo['PhysicalMostBoundVelocity']
                bound_ids  = f_sub['SubhaloParticles'][0]

                # Store all HBT Subhalos[0] fields
                for name in self.hbt_results:
                    self.hbt_results[name][snap_num] = subhalo[name]

            with h5py.File(snap_path, 'r') as f_snap:
                dm_pos = f_snap['PartType1/Coordinates'][:] - center_pos
                dm_vel = f_snap['PartType1/Velocities'][:] - center_vel
                dm_m   = f_snap['PartType1/Masses'][:]
                dm_ids = f_snap['PartType1/ParticleIDs'][:]

                if not self.is_dmo and 'PartType4' in f_snap:
                    star_pos = f_snap['PartType4/Coordinates'][:] - center_pos
                    star_vel = f_snap['PartType4/Velocities'][:] - center_vel
                    star_m   = f_snap['PartType4/Masses'][:]
                    star_ids = f_snap['PartType4/ParticleIDs'][:]
                else:
                    star_pos = star_vel = star_m = star_ids = np.array([])

            b_dm_ids   = bound_ids[bound_ids <= self.n_dm]
            b_star_ids = bound_ids[bound_ids >  self.n_dm]

            idx_dm   = self._get_fast_indices(dm_ids, b_dm_ids)
            idx_star = self._get_fast_indices(star_ids, b_star_ids)

            # Bound DM arrays
            b_pos_dm = dm_pos[idx_dm]
            b_r_dm   = np.linalg.norm(b_pos_dm, axis=1)
            b_m_dm   = dm_m[idx_dm]
            b_v_dm   = dm_vel[idx_dm]

            # Bound star arrays
            if len(star_pos) > 0:
                b_pos_star   = star_pos[idx_star]
                b_r_star     = np.linalg.norm(b_pos_star, axis=1)
                b_r2d_star   = np.linalg.norm(b_pos_star[:, :2], axis=1)
                b_m_star     = star_m[idx_star]
                b_v_star     = star_vel[idx_star]
                r_star_all   = np.linalg.norm(star_pos, axis=1)
            else:
                b_pos_star = np.empty((0, 3))
                b_r_star = b_r2d_star = b_m_star = np.array([])
                b_v_star = np.empty((0, 3))
                r_star_all = np.array([])

            # --- Computed properties ---

            # A. Stellar half-mass radii
            r_h3d, r_h2d, m_h3d, m_h2d = self.compute_half_radii(
                b_r_star, b_r2d_star, b_m_star)
            sigma_2d = (m_h2d / (np.pi * r_h2d**2)
                        if not np.isnan(r_h2d) and r_h2d > 0 else np.nan)

            # B. R200c exclusive (bound only)
            ex_r = np.concatenate([b_r_dm, b_r_star])
            ex_m = np.concatenate([b_m_dm, b_m_star])
            ex_is_star = np.concatenate([np.zeros(len(b_r_dm)), np.ones(len(b_r_star))])
            ex_r200, ex_mtot, ex_mdm, ex_mstar = self.compute_r200c_and_masses(
                ex_r, ex_m, ex_is_star)

            # B. R200c inclusive (all particles)
            r_dm_all = np.linalg.norm(dm_pos, axis=1)
            in_r = np.concatenate([r_dm_all, r_star_all])
            in_m = np.concatenate([dm_m, star_m if len(star_m) > 0 else np.array([])])
            in_is_star = np.concatenate([np.zeros(len(r_dm_all)), np.ones(len(r_star_all))])
            in_r200, in_mtot, in_mdm, in_mstar = self.compute_r200c_and_masses(
                in_r, in_m, in_is_star)

            # C. Kinematics (bound only)
            dm_rmax,   dm_vmax,   dm_sigv   = self.compute_kinematics(b_r_dm,   b_m_dm,   b_v_dm)
            star_rmax, star_vmax, star_sigv = self.compute_kinematics(b_r_star, b_m_star, b_v_star)

            s = snap_num
            self.results['Star_Rhalf_3D'][s]     = r_h3d
            self.results['Star_Rhalf_2D'][s]     = r_h2d
            self.results['Star_Mhalf_3D'][s]     = m_h3d
            self.results['Star_Mhalf_2D'][s]     = m_h2d
            self.results['Star_Sigma_2D'][s]     = sigma_2d
            self.results['Excl_R200c'][s]        = ex_r200
            self.results['Excl_Mtot_200c'][s]    = ex_mtot
            self.results['Excl_Mdm_200c'][s]     = ex_mdm
            self.results['Excl_Mstar_200c'][s]   = ex_mstar
            self.results['Incl_R200c'][s]        = in_r200
            self.results['Incl_Mtot_200c'][s]    = in_mtot
            self.results['Incl_Mdm_200c'][s]     = in_mdm
            self.results['Incl_Mstar_200c'][s]   = in_mstar
            self.results['Bound_DM_Rmax'][s]     = dm_rmax
            self.results['Bound_DM_Vmax'][s]     = dm_vmax
            self.results['Bound_DM_SigmaV'][s]   = dm_sigv
            self.results['Bound_Star_Rmax'][s]   = star_rmax
            self.results['Bound_Star_Vmax'][s]   = star_vmax
            self.results['Bound_Star_SigmaV'][s] = star_sigv

            # --- Mock observation (Wolf estimator) ---

            # Always fill HBT-derived mass scalars (need no Wolf computation)
            mbound      = float(self.hbt_results['Mbound'][s])
            mstar_bound = float(self.hbt_results['MboundType'][s, 4])
            self.mock_results['mbound'][s]       = mbound
            self.mock_results['mstar_bound'][s]  = mstar_bound
            if not np.isnan(self.mbound_0) and self.mbound_0 > 0:
                self.mock_results['f_bound'][s]  = mbound / self.mbound_0
            if mbound > 0:
                self.mock_results['mstar_over_mbound'][s] = mstar_bound / mbound

            # Wolf projection (only for non-DMO sims)
            if not self.is_dmo:
                wolf = self.compute_wolf_mock(
                    b_pos_dm, b_m_dm, b_pos_star, b_v_star, b_m_star)
                if wolf is not None:
                    self.mock_results['n_proj'][s] = wolf['n_proj']
                    for key in ('Re_mean', 'Re_std', 'sigma_los_mean', 'sigma_los_std',
                                'M_dyn_mean', 'M_dyn_std', 'M_star_Re_mean',
                                'M_DM_Re_mean', 'f_DM_true_Re', 'f_star_inferred'):
                        if key in wolf:
                            self.mock_results[key][s] = wolf[key]

            return True

        except Exception as e:
            print(f"  Error processing Snapshot {snap_num}: {e}")
            return False

    def run(self):
        print(f"Processing {self.sim_dir}  (DMO={self.is_dmo})")

        n_ok = 0
        for i in range(N_SNAPS):
            if self.process_snapshot(i):
                n_ok += 1
                if n_ok % 100 == 0:
                    print(f"  Snap {i:03d} done ({n_ok} successful so far)")

        out_path = os.path.join(self.sim_dir, "subhalo_properties.hdf5")
        with h5py.File(out_path, 'w') as f:
            grp_comp = f.create_group("Computed")
            for key, arr in self.results.items():
                grp_comp.create_dataset(key, data=arr)

            grp_hbt = f.create_group("HBT")
            for key, arr in self.hbt_results.items():
                grp_hbt.create_dataset(key, data=arr)

            grp_mock = f.create_group("Mock")
            for key, arr in self.mock_results.items():
                grp_mock.create_dataset(key, data=arr)

        print(f"  -> Saved {out_path}  ({n_ok}/{N_SNAPS} snaps processed)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Subhalo Properties from HBT & Gadget")
    parser.add_argument("sim_id", type=str, help="Simulation ID (e.g. 016 or Sim_016)")
    parser.add_argument("--base_dir", type=str, default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    args = parser.parse_args()

    extractor = SubhaloPropertyExtractor(args.sim_id, base_dir=args.base_dir)
    extractor.run()
