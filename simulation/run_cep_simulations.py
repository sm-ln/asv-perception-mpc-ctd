"""
Reproducible numerical benchmarks for:
"Toward Intelligent Ocean Surveying: A Perception-Coupled Hierarchical Predictive
Control Framework for Underactuated Autonomous Surface Vehicles".

All experiments run on a consistent 5.20 m underactuated survey USV model with:
  - Full 3-DOF Fossen nonlinear dynamics + unmodeled quadratic hydrodynamic damping
  - JONSWAP-derived synthetic forcing and attitude proxies (Sea States 2--4)
  - 4-state linearized incremental HI-MPC with sway dynamics, disturbance feedforward,
    softened heading constraints, DARE tracking terminal weight, adaptive horizon, and
    concave quadratic perception surrogate coupled to attitude/yaw-rate MBES noise
  - Event-triggered Sparse Kernel Nonlinear Disturbance Observer (SK-NDO) with
    event-gated precision leakage and bounded Euler updates
  - Full 2D coastal-reef bathymetry + online sparse GP mapping with MBES swaths

Outputs:
  - ../simulation/sim_results.json (exact quantitative tables)
  - ../figures/fig_sim_path.pdf
  - ../figures/fig_sim_errors.pdf
  - ../figures/fig_sim_disturbance.pdf
  - ../figures/fig_sim_horizon.pdf
  - ../figures/fig_sim_ablation.pdf
  - ../figures/fig_sim_survey.pdf
"""

import json
import math
import os
import platform
import time
import numpy as np
import osqp
import scipy
from scipy.linalg import expm, solve_discrete_are
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "figures")
SIM_DIR = os.path.join(BASE_DIR, "simulation")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(SIM_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Unified 5.20 m Survey USV Physical Model
# ---------------------------------------------------------------------------
class SurveyUSV:
    """5.20 m underactuated survey hull with a weak nominal open-loop yaw/sway instability at 3 m/s."""
    L = 5.20        # Length overall [m]
    B = 1.65        # Beam [m]
    m11 = 950.0     # Surge inertia [kg]
    m22 = 1120.0    # Sway inertia [kg]
    m33 = 1850.0    # Yaw inertia [kg m^2]
    d11 = 185.0     # Nominal linear surge damping [N s/m]
    d22 = 960.0     # Nominal linear sway damping [N s/m]
    d33 = 1450.0    # Nominal linear yaw damping [N m s/rad]
    # Unmodeled nonlinear quadratic damping present in the high-fidelity plant
    du2 = 42.0      # [N s^2/m^2]
    dv2 = 240.0     # [N s^2/m^2]
    dr2 = 380.0     # [N m s^2/rad^2]
    # Actuator limits
    tau_u_min = -800.0
    tau_u_max = 2200.0
    tau_r_max = 2200.0
    dtau_u_max = 120.0  # per Ts = 0.05 s (2400 N/s)
    dtau_r_max = 160.0  # per Ts = 0.05 s (3200 N m/s)
    r_max = math.radians(25.0)
    U_ref = 3.0         # Nominal survey speed [m/s]

    @classmethod
    def step(cls, state, tau_u, tau_r, d_ext, dt):
        """RK4 integration of 3-DOF nonlinear Fossen dynamics."""
        tau_u = float(np.clip(tau_u, cls.tau_u_min, cls.tau_u_max))
        tau_r = float(np.clip(tau_r, -cls.tau_r_max, cls.tau_r_max))

        def f(s):
            x, y, psi, u, v, r = s
            du_ext, dv_ext, dr_ext = d_ext
            dx = u * math.cos(psi) - v * math.sin(psi)
            dy = u * math.sin(psi) + v * math.cos(psi)
            dpsi = r
            du = (cls.m22 * v * r - cls.d11 * u - cls.du2 * abs(u) * u + tau_u + du_ext) / cls.m11
            dv = (-cls.m11 * u * r - cls.d22 * v - cls.dv2 * abs(v) * v + dv_ext) / cls.m22
            dr = ((cls.m11 - cls.m22) * u * v - cls.d33 * r - cls.dr2 * abs(r) * r + tau_r + dr_ext) / cls.m33
            return np.array([dx, dy, dpsi, du, dv, dr], dtype=float)

        k1 = f(state)
        k2 = f(state + 0.5 * dt * k1)
        k3 = f(state + 0.5 * dt * k2)
        k4 = f(state + dt * k3)
        nxt = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        nxt[2] = wrap_angle(nxt[2])
        return nxt, (tau_u, tau_r)

    @classmethod
    def nominal_residual(cls, state, v_dot_meas, tau_u, tau_r):
        """Compute lumped disturbance measurement d_meas = M*v_dot + C(v)*v + D_nom*v - tau."""
        _, _, _, u, v, r = state
        du_m, dv_m, dr_m = v_dot_meas
        d_u = cls.m11 * du_m - cls.m22 * v * r + cls.d11 * u - tau_u
        d_v = cls.m22 * dv_m + cls.m11 * u * r + cls.d22 * v
        d_r = cls.m33 * dr_m - (cls.m11 - cls.m22) * u * v + cls.d33 * r - tau_r
        return np.array([d_u, d_v, d_r], dtype=float)

    @classmethod
    def true_lumped_disturbance(cls, state, d_ext):
        """Total lumped disturbance (external + unmodeled quadratic drag)."""
        _, _, _, u, v, r = state
        return np.array([
            d_ext[0] - cls.du2 * abs(u) * u,
            d_ext[1] - cls.dv2 * abs(v) * v,
            d_ext[2] - cls.dr2 * abs(r) * r,
        ], dtype=float)


class CausalImuResidual:
    """Prior-interval kinetic residual from simulated motion and applied inputs."""

    def __init__(self, dt, seed, force_noise_std, cutoff_hz=4.0):
        if not 0.0 < cutoff_hz < 0.5 / dt:
            raise ValueError("IMU filter cutoff must be strictly below Nyquist")
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        inertia = np.array([SurveyUSV.m11, SurveyUSV.m22, SurveyUSV.m33])
        self.acceleration_std = np.asarray(force_noise_std) / inertia
        # Bilinear first-order Butterworth with an exact digital -3 dB cutoff.
        warped_cutoff = math.tan(math.pi * cutoff_hz * dt)
        self.b = warped_cutoff / (1.0 + warped_cutoff)
        self.feedback = (1.0 - warped_cutoff) / (1.0 + warped_cutoff)
        self.previous_velocity = None
        self.previous_residual = None
        self.filtered_residual = np.zeros(3)

    def sample(self, state, applied_surge, applied_yaw):
        velocity = state[3:6]
        previous = self.previous_velocity
        self.previous_velocity = velocity.copy()
        if previous is None:
            return self.filtered_residual.copy()

        # Simulate transport-compensated horizontal accelerometer readings and
        # yaw acceleration from gyro-rate differences, never wrapped headings.
        # Noise is in acceleration units before reconstructing force and moment.
        measured_acceleration = (velocity - previous) / self.dt
        measured_acceleration += self.rng.normal(0.0, self.acceleration_std)
        midpoint = state.copy()
        midpoint[3:6] = 0.5 * (velocity + previous)
        residual = SurveyUSV.nominal_residual(
            midpoint, measured_acceleration, applied_surge, applied_yaw
        )
        # Filter the complete synchronized residual so the acceleration and
        # applied-input terms receive the same delay. Initialize on real data.
        if self.previous_residual is None:
            self.filtered_residual = residual
        else:
            self.filtered_residual = (
                self.b * (residual + self.previous_residual)
                + self.feedback * self.filtered_residual
            )
        self.previous_residual = residual
        return self.filtered_residual.copy()


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# 2. JONSWAP Spectrum with Synthetic Loads and Attitude
# ---------------------------------------------------------------------------
class JonswapEnvironment:
    """Normalize the sea-surface spectrum, then generate empirical load and attitude proxies."""
    def __init__(self, Hs=2.0, Tp=7.0, gamma=3.3, current_force=(120.0, 160.0, 90.0),
                 n_comp=35, seed=42):
        self.Hs = Hs
        self.Tp = Tp
        self.fp = 1.0 / Tp
        self.wp = 2.0 * math.pi * self.fp
        self.gamma = gamma
        self.current_force = np.array(current_force, dtype=float)
        rng = np.random.default_rng(seed)
        w = np.linspace(0.55 * self.wp, 2.2 * self.wp, n_comp)
        dw = w[1] - w[0]
        sigma = np.where(w <= self.wp, 0.07, 0.09)
        r_exp = np.exp(-0.5 * ((w - self.wp) / (sigma * self.wp)) ** 2)
        S_raw = (w ** -5) * np.exp(-1.25 * (self.wp / w) ** 4) * (gamma ** r_exp)
        # Normalize so m0 = int S(w) dw = (Hs / 4)^2
        m0_target = (Hs / 4.0) ** 2
        m0_raw = np.sum(S_raw) * dw
        S = S_raw * (m0_target / m0_raw)
        self.w = w
        self.amp = np.sqrt(2.0 * S * dw)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, size=n_comp)
        self.phase_v = rng.uniform(0.0, 2.0 * math.pi, size=n_comp)
        self.phase_r = rng.uniform(0.0, 2.0 * math.pi, size=n_comp)
        self.phase_att = rng.uniform(0.0, 2.0 * math.pi, size=n_comp)

    def eval(self, t):
        arg = self.w * t + self.phase
        eta_w = float(np.sum(self.amp * np.cos(arg)))
        az = float(np.sum(-self.amp * (self.w ** 2) * np.cos(arg)))  # heave accel [m/s^2]
        # Empirical sinusoid and spectral multipliers, not a measured vessel response.
        du = self.current_force[0] + 150.0 * eta_w + 55.0 * math.sin(0.12 * t + 0.3)
        dv = self.current_force[1] + 210.0 * float(np.sum(self.amp * np.cos(self.w * t + self.phase_v))) + 65.0 * math.cos(0.09 * t)
        dr = self.current_force[2] + 240.0 * float(np.sum(self.amp * np.cos(self.w * t + self.phase_r))) + 70.0 * math.sin(0.15 * t + 0.5)
        # Prescribed roll/pitch angles [rad] and rates [rad/s]
        phi = 0.085 * float(np.sum(self.amp * np.cos(self.w * t + self.phase_att)))
        phi_dot = -0.085 * float(np.sum(self.amp * self.w * np.sin(self.w * t + self.phase_att)))
        theta = 0.045 * eta_w
        theta_dot = -0.045 * float(np.sum(self.amp * self.w * np.sin(arg)))
        return np.array([du, dv, dr], dtype=float), az, (phi, theta, phi_dot, theta_dot)


def multi_harmonic_disturbance(t):
    """Scenario 1: Deterministic multi-harmonic environmental loads (omega in 0.18-0.65 rad/s)."""
    du = 180.0 + 160.0 * math.sin(0.25 * t + 0.10) + 70.0 * math.sin(0.55 * t + 0.40)
    dv = 210.0 + 190.0 * math.sin(0.18 * t + 0.20) + 85.0 * math.sin(0.42 * t + 0.60)
    dr = 160.0 + 220.0 * math.sin(0.30 * t + 0.30) + 95.0 * math.sin(0.65 * t + 0.80)
    az = 0.65 * math.sin(0.95 * t) + 0.35 * math.sin(1.25 * t + 0.5)
    att = (0.05 * math.sin(0.95 * t), 0.025 * math.cos(0.95 * t),
           0.048 * math.cos(0.95 * t), -0.024 * math.sin(0.95 * t))
    return np.array([du, dv, dr], dtype=float), az, att


# ---------------------------------------------------------------------------
# 3. Reference Path Parameterizations (C^2 Smooth Curved Path & Survey Lawn)
# ---------------------------------------------------------------------------
class CurvedSurveyPath:
    """Smooth coastal survey trajectory parameterized by the world x-coordinate."""
    def __init__(self):
        # Path parameter s in [0, 560] m
        self.s_max = 560.0

    def eval(self, s):
        # Smooth S-bend + coastal headland turn
        x = s
        y = 35.0 * math.sin(0.014 * s) + 18.0 * math.sin(0.029 * s + 0.4)
        dx = 1.0
        dy = 35.0 * 0.014 * math.cos(0.014 * s) + 18.0 * 0.029 * math.cos(0.029 * s + 0.4)
        ddx = 0.0
        ddy = -35.0 * (0.014 ** 2) * math.sin(0.014 * s) - 18.0 * (0.029 ** 2) * math.sin(0.029 * s + 0.4)
        speed_param = math.hypot(dx, dy)
        alpha = math.atan2(dy, dx)
        kappa = (dx * ddy - dy * ddx) / (speed_param ** 3)
        return x, y, alpha, kappa, speed_param


class SurveyTransectPath:
    """Sampled lawnmower route with interpolated waypoints and finite-difference curvature."""
    def __init__(self, width=200.0, spacing=42.0, n_legs=4, n_pts=4000):
        # Build smooth polyline with circular fillet turns
        R = spacing / 2.0
        pts = []
        for leg in range(n_legs):
            y_leg = 20.0 + leg * spacing
            if leg % 2 == 0:
                xs = np.linspace(20.0, 20.0 + width, 200)
                for xv in xs:
                    pts.append((xv, y_leg))
                if leg < n_legs - 1:
                    cx, cy = 20.0 + width, y_leg + R
                    angs = np.linspace(-math.pi / 2.0, math.pi / 2.0, 80)[1:-1]
                    for a in angs:
                        pts.append((cx + R * math.cos(a), cy + R * math.sin(a)))
            else:
                xs = np.linspace(20.0 + width, 20.0, 200)
                for xv in xs:
                    pts.append((xv, y_leg))
                if leg < n_legs - 1:
                    cx, cy = 20.0, y_leg + R
                    angs = np.linspace(-math.pi / 2.0, -1.5 * math.pi, 80)[1:-1]
                    for a in angs:
                        pts.append((cx + R * math.cos(a), cy + R * math.sin(a)))
        pts = np.array(pts)
        diffs = np.diff(pts, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        s_cum = np.concatenate([[0.0], np.cumsum(ds)])
        self.s_max = float(s_cum[-1])
        self.s_grid = np.linspace(0.0, self.s_max, n_pts)
        self.x_grid = np.interp(self.s_grid, s_cum, pts[:, 0])
        self.y_grid = np.interp(self.s_grid, s_cum, pts[:, 1])
        # Smooth derivatives via finite differences
        ds_u = self.s_grid[1] - self.s_grid[0]
        dx = np.gradient(self.x_grid, ds_u)
        dy = np.gradient(self.y_grid, ds_u)
        ddx = np.gradient(dx, ds_u)
        ddy = np.gradient(dy, ds_u)
        sp = np.hypot(dx, dy)
        self.alpha_grid = np.arctan2(dy, dx)
        self.kappa_grid = (dx * ddy - dy * ddx) / np.maximum(sp ** 3, 1e-6)
        self.sp_grid = sp

    def eval(self, s):
        s_c = float(np.clip(s, 0.0, self.s_max - 1e-6))
        idx = s_c / self.s_max * (len(self.s_grid) - 1)
        i0 = int(idx)
        i1 = min(i0 + 1, len(self.s_grid) - 1)
        w = idx - i0
        x = (1 - w) * self.x_grid[i0] + w * self.x_grid[i1]
        y = (1 - w) * self.y_grid[i0] + w * self.y_grid[i1]
        da = wrap_angle(self.alpha_grid[i1] - self.alpha_grid[i0])
        alpha = wrap_angle(self.alpha_grid[i0] + w * da)
        kappa = (1 - w) * self.kappa_grid[i0] + w * self.kappa_grid[i1]
        sp = (1 - w) * self.sp_grid[i0] + w * self.sp_grid[i1]
        return float(x), float(y), float(alpha), float(kappa), float(sp)


# ---------------------------------------------------------------------------
# 4. Event-Triggered Sparse Kernel Nonlinear Disturbance Observer (SK-NDO)
# ---------------------------------------------------------------------------
DISTURBANCE_SCALE = np.array([1500.0, 1500.0, 1200.0])  # [N, N, N m]


class SparseKernelNDO:
    """
    Sparse Kernel Nonlinear Disturbance Observer (SK-NDO) with:
      - Unit-normalized state feature vector + [sin(psi), cos(psi)] encoding
      - Streaming center adaptation, spawning, and pruning (bounded dictionary <= M_dict)
      - Active set selection |J(t)| <= M_max
      - Lyapunov-consistent negative-sign adaptive weight law with leaky precision update
      - Event-triggered weight update (or periodic / offline modes for ablation)
    """
    def __init__(self, mode="event", K_diag=(3.2, 3.0, 3.4), M_max=3, M_dict=18,
                 sigma_kernel=0.85, eta=16.0, sigma_w=0.18, lambda_p=0.12,
                 sigma_n=1.25, delta_th=18.0 / 1500.0, ddelta_th=35.0 / 1500.0, dt=0.05):
        self.mode = mode  # "event", "online", "offline", "standard_ndo"
        self.K = np.array(K_diag, dtype=float)
        # P solves P*K + K^T*P = Q; with Q = diag(2,2,2), P = diag(1/K_i)
        self.P_diag = 1.0 / self.K
        self.M_max = M_max
        self.M_dict = M_dict
        self.sigma_k = sigma_kernel
        self.eta = eta
        self.sigma_w = sigma_w
        self.lambda_p = lambda_p
        self.sigma_n = sigma_n
        self.p_min = 1.0
        self.p_max = self.p_min + 1.0 / (lambda_p * sigma_n * sigma_n)
        self.delta_th = delta_th
        self.ddelta_th = ddelta_th
        self.dt = dt
        # Scaling factors for dimensionless feature vector [sin(psi), cos(psi), u, v, r, tau_u, tau_r]
        self.scales = np.array([1.0, 1.0, 3.5, 1.2, 0.5, 1500.0, 1200.0])
        self.reset()

    def reset(self):
        self.d_hat = np.zeros(3, dtype=float)
        self.e_prev = np.zeros(3, dtype=float)
        self.e_dot_filt = np.zeros(3, dtype=float)
        self.centers = []
        self.weights = []       # list of R^3 vectors a_j
        self.precisions = []    # list of scalars p_j = v_j^{-1}
        self.act_ema = []       # exponentially weighted activation for pruning
        self.low_act_time = []
        self.n_updates = 0
        self.n_steps = 0
        self.frozen = False

    def freeze_for_offline(self):
        self.frozen = True

    def _feature(self, state, tau_u, tau_r):
        _, _, psi, u, v, r = state
        raw = np.array([math.sin(psi), math.cos(psi), u, v, r, tau_u, tau_r], dtype=float)
        return raw / self.scales

    def step(self, state, d_meas, tau_u, tau_r):
        t0 = time.perf_counter()
        self.n_steps += 1
        e_hat = self.d_hat - d_meas
        # Low-pass filtered derivative of surrogate residual to avoid differentiating IMU noise
        e_dot_raw = (e_hat - self.e_prev) / self.dt
        self.e_dot_filt = 0.80 * self.e_dot_filt + 0.20 * e_dot_raw
        e_dot = self.e_dot_filt
        self.e_prev = e_hat.copy()

        if self.mode == "standard_ndo":
            # Conventional linear NDO without kernel learning
            self.d_hat = self.d_hat + self.dt * (-self.K * e_hat)
            return self.d_hat.copy(), (time.perf_counter() - t0) * 1e3, False

        xa = self._feature(state, tau_u, tau_r)

        # Spawn initial or distant center if allowed
        allow_adapt = not (self.mode == "offline" and self.frozen)
        if len(self.centers) == 0:
            self.centers.append(xa.copy())
            self.weights.append(np.zeros(3, dtype=float))
            self.precisions.append(self.p_min)
            self.act_ema.append(1.0)
            self.low_act_time.append(0.0)
        else:
            dists = np.array([np.linalg.norm(xa - c) for c in self.centers])
            if allow_adapt and np.min(dists) > 1.6 * self.sigma_k and len(self.centers) < self.M_dict:
                self.centers.append(xa.copy())
                self.weights.append(np.zeros(3, dtype=float))
                self.precisions.append(self.p_min)
                self.act_ema.append(1.0)
                self.low_act_time.append(0.0)
                dists = np.append(dists, 0.0)

        dists = np.array([np.linalg.norm(xa - c) for c in self.centers])
        k_vals = np.exp(-(dists ** 2) / (2.0 * self.sigma_k ** 2))

        # Active set selection: k_j >= 0.7 * max(k) capped at M_max
        k_max = float(np.max(k_vals))
        cand = np.where(k_vals >= 0.7 * k_max)[0]
        if len(cand) > self.M_max:
            cand = cand[np.argsort(k_vals[cand])[-self.M_max:]]

        # Evaluate learned correction W_ker(xa)
        W_ker = np.zeros(3, dtype=float)
        for j in cand:
            W_ker += self.weights[j] * k_vals[j]

        # Observer dynamics: d_hat_dot = -K * e_hat + W_ker
        self.d_hat = self.d_hat + self.dt * (-self.K * e_hat + W_ker)
        self.d_hat = np.clip(self.d_hat, -2500.0, 2500.0)

        # Trigger condition
        triggered = False
        if allow_adapt:
            if self.mode == "online":
                triggered = True
            elif self.mode == "event":
                if (np.linalg.norm(e_hat / DISTURBANCE_SCALE) > self.delta_th
                        or np.linalg.norm(e_dot / DISTURBANCE_SCALE) > self.ddelta_th):
                    triggered = True
            elif self.mode == "offline":
                triggered = True  # during initial training segment only

        if triggered:
            self.n_updates += 1
            for j in cand:
                # Competitive center update
                if dists[j] < 1.5 * self.sigma_k:
                    self.centers[j] = self.centers[j] + 0.04 * (xa - self.centers[j])
                # Exponentially forgotten precision update: dp/dt = -lambda_p*(p - p_min) + k^2/sigma_n^2
                dp = -self.lambda_p * (self.precisions[j] - self.p_min) + (k_vals[j] ** 2) / (self.sigma_n ** 2)
                self.precisions[j] = float(np.clip(self.precisions[j] + self.dt * dp, self.p_min, self.p_max))
                varpi_j = self.eta / self.precisions[j]
                # Lyapunov-consistent NEGATIVE-SIGN adaptive weight law with leakage:
                # da_j/dt = -varpi_j * (P * e_hat * k_j + sigma_w * a_j)
                da = -varpi_j * (self.P_diag * e_hat * k_vals[j] + self.sigma_w * self.weights[j])
                self.weights[j] = np.clip(self.weights[j] + self.dt * da, -2000.0, 2000.0)

        # Pruning maintenance (every step EMA update)
        if allow_adapt and len(self.centers) > self.M_max:
            keep = []
            for j in range(len(self.centers)):
                self.act_ema[j] = 0.96 * self.act_ema[j] + 0.04 * k_vals[j]
                if self.act_ema[j] < 0.05:
                    self.low_act_time[j] += self.dt
                else:
                    self.low_act_time[j] = 0.0
                if self.low_act_time[j] < 10.0:
                    keep.append(j)
            if len(keep) >= 1 and len(keep) < len(self.centers):
                self.centers = [self.centers[j] for j in keep]
                self.weights = [self.weights[j] for j in keep]
                self.precisions = [self.precisions[j] for j in keep]
                self.act_ema = [self.act_ema[j] for j in keep]
                self.low_act_time = [self.low_act_time[j] for j in keep]

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return self.d_hat.copy(), elapsed_ms, triggered


# ---------------------------------------------------------------------------
# 5. Scaled Convex QP and Actuator-Domain Utilities
# ---------------------------------------------------------------------------
ACTUATOR_MIN = np.array([-SurveyUSV.tau_r_max, SurveyUSV.tau_u_min])
ACTUATOR_MAX = np.array([SurveyUSV.tau_r_max, SurveyUSV.tau_u_max])
ACTUATOR_SLEW = np.array([SurveyUSV.dtau_r_max, SurveyUSV.dtau_u_max])
ACTUATOR_QP_TOL = 1e-3  # N or N m, for predicted box/actuator-amplitude constraints
ANGLE_QP_TOL = 1e-6     # rad or rad/s, for predicted yaw/heading and heading slack


def limit_actuator_command(previous, requested):
    """Apply both amplitude and slew bounds to the actual [yaw, surge] command."""
    command = np.clip(requested, np.maximum(ACTUATOR_MIN, previous - ACTUATOR_SLEW),
                      np.minimum(ACTUATOR_MAX, previous + ACTUATOR_SLEW))
    # Subtraction at a bound can round outward by one representable value.
    return np.where(np.abs(command - previous) > ACTUATOR_SLEW,
                    np.nextafter(command, previous), command)


class ScaledQPSolver:
    """Cache OSQP workspaces by horizon size and solve with row and variable scaling."""

    def __init__(self):
        self.workspaces = {}

    def solve(self, H, g, A, b, lb, ub, warm_start):
        if not all(np.all(np.isfinite(v)) for v in (H, g, A, b, lb, ub, warm_start)):
            return None, "nonfinite problem data", 0
        size = len(g)
        scale = np.maximum(0.5 * (ub - lb), 1e-3)
        H_scaled = H * scale[:, None] * scale[None, :]
        g_scaled = g * scale
        obj_scale = max(1.0, np.max(np.abs(np.diag(H_scaled))), np.max(np.abs(g_scaled)))
        H_scaled /= obj_scale
        g_scaled /= obj_scale

        A_scaled = A * scale[None, :]
        row_scale = np.maximum(np.linalg.norm(A_scaled, axis=1), 1e-8)
        constraints = np.vstack((np.eye(size), A_scaled / row_scale[:, None]))
        lower = np.concatenate((lb / scale, np.full(len(b), -np.inf)))
        upper = np.concatenate((ub / scale, b / row_scale))
        rows = len(lower)
        key = (size, rows)
        # Store all upper-triangular Hessian entries and all constraint entries in
        # column order. The coefficient sparsity can change with the operating point.
        column, row = np.tril_indices(size)
        h_values = H_scaled[row, column]
        a_values = constraints.ravel(order="F")
        solver = self.workspaces.get(key)
        if solver is None:
            H_sparse = csc_matrix((h_values, (row, column)), shape=(size, size))
            A_sparse = csc_matrix((a_values, np.tile(np.arange(rows), size),
                                   np.arange(size + 1) * rows), shape=(rows, size))
            solver = osqp.OSQP()
            solver.setup(P=H_sparse, q=g_scaled, A=A_sparse, l=lower, u=upper,
                         verbose=False, eps_abs=2e-7, eps_rel=2e-7, max_iter=1500,
                         check_termination=10, adaptive_rho_interval=25, polishing=True)
            self.workspaces[key] = solver
        else:
            solver.update(Px=h_values, q=g_scaled, Ax=a_values, l=lower, u=upper)
        solver.warm_start(x=warm_start / scale)
        result = solver.solve(raise_error=False)
        status = result.info.status.lower()
        if status in ("primal infeasible", "primal infeasible inaccurate",
                      "dual infeasible", "dual infeasible inaccurate", "problem non convex"):
            return None, status, int(result.info.iter)
        candidate = None if result.x is None else result.x * scale
        return candidate, status, int(result.info.iter)


def constraint_violations(plan, A, b, lb, ub):
    """Return nonnegative violations in native units for each constraint family."""
    moves = len(plan) - 1
    box_violation = np.maximum(lb - plan, plan - ub)
    linear_violation = A @ plan - b
    # Four amplitude rows per move pair, then two yaw-rate and two heading rows per state.
    amplitude_rows = 2 * moves
    angle_violation = linear_violation[amplitude_rows:].reshape(-1, 4)
    return {
        "amplitude": max(0.0, float(np.max(linear_violation[:amplitude_rows]))),
        "slew": max(0.0, float(np.max(box_violation[:moves]))),
        "yaw_rate": max(0.0, float(np.max(angle_violation[:, :2]))),
        "heading": max(0.0, float(np.max(angle_violation[:, 2:]))),
        "slack": max(0.0, float(box_violation[moves])),
    }


def satisfies_qp_constraints(violations):
    return (max(violations["amplitude"], violations["slew"]) <= ACTUATOR_QP_TOL
            and max(violations["yaw_rate"], violations["heading"], violations["slack"]) <= ANGLE_QP_TOL)


def find_feasible_plan(A, b, lb, ub):
    """Look for a feasible horizon independently of the QP tracking objective."""
    scale = np.maximum(0.5 * (ub - lb), 1e-3)
    scaled_A = A * scale[None, :]
    row_scale = np.maximum(np.linalg.norm(scaled_A, axis=1), 1e-8)
    objective = np.zeros(len(lb))
    objective[-1] = 1.0  # Prefer the smallest heading slack among feasible plans.
    result = linprog(objective, A_ub=scaled_A / row_scale[:, None], b_ub=b / row_scale,
                     bounds=list(zip(lb / scale, ub / scale)), method="highs")
    return (result.x * scale if result.success else None), int(result.status)


# ---------------------------------------------------------------------------
# 6. Wave Intensity Estimator (Single-Bin DFT on Heave Acceleration)
# ---------------------------------------------------------------------------
class WaveIntensityEstimator:
    def __init__(self, window_len=60, dt=0.05, gamma_max=1.8):
        self.buf = np.zeros(window_len)
        self.dt = dt
        self.gamma_max = gamma_max

    def update(self, az):
        self.buf[:-1] = self.buf[1:]
        self.buf[-1] = az
        # With 60 samples at 20 Hz the mask selects only the 0.333 Hz bin.
        spec = np.abs(np.fft.rfft(self.buf)) / len(self.buf)
        freqs = np.fft.rfftfreq(len(self.buf), d=self.dt)
        mask = (freqs >= 0.08) & (freqs <= 0.55)
        gamma_w = float(np.max(spec[mask])) if np.any(mask) else 0.0
        return gamma_w, float(np.clip(gamma_w / self.gamma_max, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 7. ARLOS Guidance + 4-State Perception-Coupled Hierarchical MPC
# ---------------------------------------------------------------------------
class PerceptionHierarchicalMPC:
    """
    4-state linearized incremental HI-MPC:
      State x_bar = [psi, r, u, v]^T
      Input tau_t = [tau_r, tau_u]^T (incremental Delta tau_t over control horizon Nc)
      Includes:
        - Dimensionally consistent ARLOS guidance with wave-intensity look-ahead
        - Full 3-channel disturbance feedforward [d_u, d_v, d_r]
        - Softened heading error constraint |psi - psi_d| <= delta_psi_max + s_psi
        - Hard yaw-rate constraint |r| <= r_max and actuator amplitude/rate bounds
      - DARE terminal weight P_f on the augmented nominal tracking state
        - Environment-adaptive prediction horizon N_p(k) in [N_min, N_max]
        - Locally concave quadratic perception surrogate modulated by attitude noise
    """
    def __init__(self, dt=0.05, rho_info=0.0, adaptive_horizon=True,
                 Np_fixed=10, Np_min=6, Np_max=18, mode="proposed",
                 survey_policy=False):
        self.dt = dt
        self.rho_info = rho_info
        self.adaptive_horizon = adaptive_horizon
        self.Np_fixed = Np_fixed
        self.Np_min = Np_min
        self.Np_max = Np_max
        self.mode = mode
        self.survey_policy = survey_policy or rho_info > 1e-6
        # Guidance parameters
        self.Delta_min = 0.5 * SurveyUSV.L     # 2.60 m
        self.Delta_max = 18.0                  # [m]
        self.k_Delta = 0.45                    # dimensionless
        self.c_w = 0.85                        # dimensionless
        self.eps0 = 0.15
        self.K2_int = 0.0
        self.xe_prev = 0.0
        self.tau_prev = np.array([0.0, 960.0])  # [tau_r, tau_u]
        self.wave_est = WaveIntensityEstimator(window_len=60, dt=dt)
        self.qp_solver = ScaledQPSolver()
        self.previous_plan = None
        self.last_qp_status = "not solved"
        self.qp_diagnostics = dict.fromkeys((
            "qp_calls", "qp_solved", "qp_feasible_suboptimal", "qp_fallback_shift",
            "qp_fallback_hold", "qp_fallback_feasibility_solve", "qp_lp_infeasible",
            "qp_fallback_no_feasible_horizon", "qp_fallback_first_step",
            "qp_first_step_yaw_unavoidable", "qp_failed_validation", "qp_nonfinite",
            "qp_max_iterations", "qp_total_iterations", "qp_trim_outside_actuator_bounds",
            "max_candidate_amplitude_violation", "max_candidate_slew_violation",
            "max_candidate_yaw_rate_violation_rad_s", "max_candidate_heading_violation_rad",
            "max_candidate_slack_violation_rad", "max_accepted_amplitude_violation",
            "max_accepted_slew_violation", "max_accepted_yaw_rate_violation_rad_s",
            "max_accepted_heading_violation_rad", "max_accepted_slack_violation_rad",
            "max_executed_amplitude_violation", "max_executed_slew_violation",
        ), 0)
        # Precompute nominal discrete model + DARE terminal matrix P_f at U_ref
        self.Ad_nom, self.Bd_nom, _, _ = self._linearize(SurveyUSV.U_ref, 0.0, 0.0)
        self.Pf = self._compute_terminal_P()

    def _linearize(self, u0, v0, r0):
        # Continuous-time linearized 4-state model x_bar = [psi, r, u, v]^T
        m11, m22, m33 = SurveyUSV.m11, SurveyUSV.m22, SurveyUSV.m33
        d11, d22, d33 = SurveyUSV.d11, SurveyUSV.d22, SurveyUSV.d33
        Ac = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -d33 / m33, (m11 - m22) * v0 / m33, (m11 - m22) * u0 / m33],
            [0.0, m22 * v0 / m11, -d11 / m11, m22 * r0 / m11],
            [0.0, -m11 * u0 / m22, -m11 * r0 / m22, -d22 / m22],
        ], dtype=float)
        Bc = np.array([
            [0.0, 0.0],
            [1.0 / m33, 0.0],
            [0.0, 1.0 / m11],
            [0.0, 0.0],
        ], dtype=float)
        Ec = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0 / m33],
            [1.0 / m11, 0.0, 0.0],
            [0.0, 1.0 / m22, 0.0],
        ], dtype=float)
        c_c = np.array([0.0, -(m11 - m22) * u0 * v0 / m33,
                        -m22 * v0 * r0 / m11, m11 * u0 * r0 / m22])
        # The last column integrates the constant affine Taylor offset over the sample.
        M_aug = np.zeros((10, 10))
        M_aug[:4, :4] = Ac
        M_aug[:4, 4:6] = Bc
        M_aug[:4, 6:9] = Ec
        M_aug[:4, 9] = c_c
        E_exp = expm(M_aug * self.dt)
        return E_exp[:4, :4], E_exp[:4, 4:6], E_exp[:4, 6:9], E_exp[:4, 9]

    def _compute_terminal_P(self):
        # Augmented error system xi = [e_xbar (4), e_tau (2)]^T
        A_xi = np.block([
            [self.Ad_nom, self.Bd_nom],
            [np.zeros((2, 4)), np.eye(2)]
        ])
        B_xi = np.vstack([self.Bd_nom, np.eye(2)])
        Q_xi = np.diag([1800.0, 140.0, 240.0, 2.0, 1e-5, 1e-5])
        R_xi = np.diag([2.5e-4, 2.0e-4])
        Pf = solve_discrete_are(A_xi, B_xi, Q_xi, R_xi)
        return Pf

    def _shifted_plan(self, control_moves, A, b, slack_max):
        if self.previous_plan is None:
            return None
        shifted = self.previous_plan[2:-1]
        plan = np.zeros(control_moves + 1)
        count = min(len(shifted), control_moves)
        plan[:count] = shifted[:count]
        return self._fit_slack(plan, A, b, slack_max)

    @staticmethod
    def _fit_slack(plan, A, b, slack_max):
        heading_rows = slice(2 * (len(plan) - 1), None)
        residuals = (A[heading_rows, :-1] @ plan[:-1] - b[heading_rows]).reshape(-1, 4)
        plan[-1] = np.clip(np.max(residuals[:, 2:]), 0.0, slack_max)
        return plan

    def _record_violations(self, kind, violations):
        suffixes = {"amplitude": "_violation", "slew": "_violation",
                    "yaw_rate": "_violation_rad_s", "heading": "_violation_rad",
                    "slack": "_violation_rad"}
        for name, violation in violations.items():
            key = f"max_{kind}_{name}{suffixes[name]}"
            self.qp_diagnostics[key] = max(self.qp_diagnostics[key], violation)

    def _canonical_plan(self, plan):
        """Remove roundoff at bounds without executing command increments outside the box."""
        plan = plan.copy()
        command = self.tau_prev
        for start in range(0, len(plan) - 1, 2):
            move = slice(start, start + 2)
            next_command = limit_actuator_command(command, command + plan[move])
            plan[move] = next_command - command
            command = next_command
        return plan

    def _first_step_yaw_fallback(self, r_free, yaw_gain):
        """Minimize the one-step yaw-rate violation over feasible actuator moves."""
        lower = np.maximum(-ACTUATOR_SLEW, ACTUATOR_MIN - self.tau_prev)
        upper = np.minimum(ACTUATOR_SLEW, ACTUATOR_MAX - self.tau_prev)
        r_target = np.clip(r_free, -SurveyUSV.r_max, SurveyUSV.r_max)
        extreme = np.where(r_free * yaw_gain > 0.0, lower, upper)
        change = float(yaw_gain @ extreme)
        if change == 0.0:
            delta = np.zeros(2)
        else:
            delta = np.clip((r_target - r_free) / change, 0.0, 1.0) * extreme
        if abs(r_free + yaw_gain @ delta) - SurveyUSV.r_max > ANGLE_QP_TOL:
            self.qp_diagnostics["qp_first_step_yaw_unavoidable"] += 1
        if np.any(delta):
            self.qp_diagnostics["qp_fallback_first_step"] += 1
        return delta

    def _select_control_move(self, H, g, A, b, lb, ub, r_free, yaw_gain):
        diagnostics = self.qp_diagnostics
        diagnostics["qp_calls"] += 1
        if not all(np.all(np.isfinite(v)) for v in (H, g, A, b, r_free, yaw_gain)):
            diagnostics["qp_nonfinite"] += 1
            diagnostics["qp_fallback_no_feasible_horizon"] += 1
            self.previous_plan = None
            self.last_qp_status = "nonfinite problem data: amplitude/slew-safe hold"
            return np.zeros(2)

        shifted = self._shifted_plan(len(g) - 1, A, b, ub[-1])
        hold = self._fit_slack(np.zeros(len(g)), A, b, ub[-1])
        warm_start = hold if shifted is None else shifted
        try:
            plan, status, iterations = self.qp_solver.solve(H, g, A, b, lb, ub, warm_start)
        except osqp.OSQPException:
            plan, status, iterations = None, "solver error", 0
        diagnostics["qp_total_iterations"] += iterations
        diagnostics["qp_max_iterations"] = max(diagnostics["qp_max_iterations"], iterations)
        accepted = None
        if plan is not None and np.all(np.isfinite(plan)):
            violations = constraint_violations(plan, A, b, lb, ub)
            self._record_violations("candidate", violations)
            if satisfies_qp_constraints(violations):
                bounded_plan = self._canonical_plan(plan)
                if satisfies_qp_constraints(constraint_violations(bounded_plan, A, b, lb, ub)):
                    accepted = bounded_plan
                    key = "qp_solved" if status == "solved" else "qp_feasible_suboptimal"
                    diagnostics[key] += 1
        if accepted is None:
            diagnostics["qp_failed_validation"] += 1
            if plan is not None and not np.all(np.isfinite(plan)):
                diagnostics["qp_nonfinite"] += 1
            for fallback, name in ((shifted, "shift"), (hold, "hold")):
                if fallback is None:
                    continue
                fallback = self._canonical_plan(fallback)
                if satisfies_qp_constraints(constraint_violations(fallback, A, b, lb, ub)):
                    accepted = fallback
                    diagnostics[f"qp_fallback_{name}"] += 1
                    status = f"{status}: feasible {name}"
                    break
            if accepted is None:
                feasible, lp_status = find_feasible_plan(A, b, lb, ub)
                if lp_status == 2:
                    diagnostics["qp_lp_infeasible"] += 1
                if feasible is not None and np.all(np.isfinite(feasible)):
                    feasible = self._canonical_plan(feasible)
                    if satisfies_qp_constraints(constraint_violations(feasible, A, b, lb, ub)):
                        accepted = feasible
                        diagnostics["qp_fallback_feasibility_solve"] += 1
                        status = f"{status}: validated linear feasibility solve"
        self.previous_plan = accepted
        self.last_qp_status = status
        if accepted is not None:
            self._record_violations("accepted", constraint_violations(accepted, A, b, lb, ub))
            return accepted[:2]

        diagnostics["qp_fallback_no_feasible_horizon"] += 1
        self.last_qp_status = f"{status}: no validated horizon, one-step yaw fallback"
        return self._first_step_yaw_fallback(r_free, yaw_gain)

    def guidance(self, state, path, s_path, az, y_perc_offset=0.0):
        x, y, psi, u, v, r = state
        xp, yp, alpha_p, kappa, sp = path.eval(s_path)
        ca, sa = math.cos(alpha_p), math.sin(alpha_p)
        xe = ca * (x - xp) + sa * (y - yp)
        ye = -sa * (x - xp) + ca * (y - yp)
        U = max(math.hypot(u, v), 0.25)
        beta = math.atan2(v, max(u, 0.2))

        gamma_w, gamma_bar = self.wave_est.update(az)
        # Dimensionally consistent look-ahead distance [m]
        Delta_l = self.Delta_min + self.k_Delta * (U / SurveyUSV.U_ref) * math.sqrt(
            self.Delta_min ** 2 + xe ** 2 + ye ** 2
        ) * (1.0 + self.c_w * gamma_bar)
        Delta_l = float(np.clip(Delta_l, self.Delta_min, self.Delta_max))

        # Harmonized perception-coupled cross-track reference (gated off on sharp turns)
        ye_eff = ye - (y_perc_offset if abs(kappa) < 0.015 else 0.0)
        psi_d = wrap_angle(alpha_p + math.atan2(-ye_eff, Delta_l) - beta)

        # Bounded adaptive gains with leaky integral
        xe_dot = (xe - self.xe_prev) / self.dt
        self.xe_prev = xe
        self.K2_int = math.exp(-0.4 * self.dt) * self.K2_int + abs(xe_dot) * self.dt
        K1 = 0.4 + 0.8 * math.exp(-0.5 * abs(xe))
        K2 = 0.15 + 0.45 * min(self.K2_int / 2.5, 1.0)
        Up = U * Delta_l / math.sqrt(Delta_l ** 2 + ye_eff ** 2) + K1 * xe + K2 * math.tanh(xe / self.eps0)
        Up = max(Up, 0.0)
        s_next = min(s_path + self.dt * Up / max(sp, 1e-6), path.s_max)
        return xe, ye, psi_d, s_next, alpha_p, kappa, gamma_w, gamma_bar, Delta_l

    def compute_horizon(self, kappa, d_obs, gamma_bar):
        if not self.adaptive_horizon:
            Np = self.Np_fixed
        else:
            d_th = 38.0
            obs_term = max(0.0, (d_th - d_obs) / d_th) * 6.5
            curv_term = min(abs(kappa) / 0.028, 1.0) * 5.0
            wave_term = gamma_bar * 5.5
            Np = int(np.clip(round(self.Np_min + curv_term + obs_term + wave_term),
                             self.Np_min, self.Np_max))
        Nc = max(2, int(math.ceil(Np / 2.0)))
        return Np, Nc

    def step(self, state, path, s_path, u_d, d_hat, az, att, d_obs=100.0,
             info_surrogate=None, y_perc_offset=0.0):
        t0 = time.perf_counter()
        xe, ye, psi_d, s_next, alpha_p, kappa, gamma_w, gamma_bar, Delta_l = self.guidance(
            state, path, s_path, az, y_perc_offset=y_perc_offset
        )
        Np, Nc = self.compute_horizon(kappa, d_obs, gamma_bar)
        x, y, psi, u, v, r = state
        phi, theta, phi_dot, theta_dot = att

        # Unwrap psi_d relative to current psi so heading error is smooth
        e_psi0 = wrap_angle(psi - psi_d)
        psi_d_unwrapped = psi - e_psi0

        # Local linearization around current velocity
        u0 = max(u, 0.5)
        Ad, Bd, Ed, c_d = self._linearize(u0, v, r)

        # Build condensed prediction matrices over Np steps, Nc control moves (Delta tau_t)
        # Augmented state xi = [psi, r, u, v, tau_r, tau_u]^T (dim 6)
        A_xi = np.block([
            [Ad, Bd],
            [np.zeros((2, 4)), np.eye(2)]
        ])
        B_xi = np.vstack([Bd, np.eye(2)])
        E_xi = np.vstack([Ed, np.zeros((2, 3))])
        affine_xi = np.concatenate((c_d, np.zeros(2)))

        xi0 = np.array([psi, r, u, v, self.tau_prev[0], self.tau_prev[1]], dtype=float)
        # Solve the frozen affine model's unconstrained trim at r=0 and u=u_d.
        # The QP constrains the actual commands even when a trim is out of range.
        v_ref = (d_hat[1] + SurveyUSV.m11 * r * (u0 - u_d)) / SurveyUSV.d22
        tau_u_eq = SurveyUSV.d11 * u_d - d_hat[0] - SurveyUSV.m22 * r * (v_ref - v)
        tau_r_eq = -d_hat[2] - (SurveyUSV.m11 - SurveyUSV.m22) * (v * u_d + u0 * v_ref - u0 * v)
        tau_ref = np.array([tau_r_eq, tau_u_eq])
        if np.any((tau_ref < ACTUATOR_MIN) | (tau_ref > ACTUATOR_MAX)):
            self.qp_diagnostics["qp_trim_outside_actuator_bounds"] += 1
        xi_ref = np.array([psi_d_unwrapped, 0.0, u_d, v_ref, tau_r_eq, tau_u_eq], dtype=float)

        # Rollout free response Phi_free (Np x 6) and control sensitivity S_mat (6*Np x 2*Nc)
        Phi_free = np.zeros((Np, 6))
        S_blocks = np.zeros((Np, 6, 2 * Nc))
        xi_cur = xi0.copy()
        A_pow = [np.eye(6)]
        for i in range(1, Np + 1):
            A_pow.append(A_pow[-1] @ A_xi)
            xi_cur = A_xi @ xi_cur + E_xi @ d_hat + affine_xi
            Phi_free[i - 1] = xi_cur
            for j in range(min(i, Nc)):
                S_blocks[i - 1, :, 2 * j:2 * j + 2] = A_pow[i - 1 - j] @ B_xi

        # Assemble quadratic cost in z = [Delta_Pi (2*Nc), s_psi (1)]^T
        n_u = 2 * Nc
        n_z = n_u + 1
        H = np.zeros((n_z, n_z))
        g = np.zeros(n_z)

        # Stage weights: when perception mode (rho_info > 0) is active, relax heading stiffness
        # slightly within the survey overlap corridor so the concave surrogate steers laterally
        if self.survey_policy:
            Q_stage = np.diag([240.0, 120.0, 220.0, 2.0, 0.0, 0.0])
            rho_psi = 360.0
            delta_psi_max = math.radians(12.0)
        else:
            Q_stage = np.diag([1600.0, 120.0, 220.0, 2.0, 0.0, 0.0])
            rho_psi = 1200.0
            delta_psi_max = math.radians(2.0)
        R_delta = np.diag([2.5e-4, 2.0e-4])

        for i in range(Np):
            Si = S_blocks[i]
            err_i = Phi_free[i] - xi_ref
            W = self.Pf if i == Np - 1 and not self.survey_policy else Q_stage
            H[:n_u, :n_u] += 2.0 * (Si.T @ W @ Si)
            g[:n_u] += 2.0 * (Si.T @ W @ err_i)

        for j in range(Nc):
            H[2 * j:2 * j + 2, 2 * j:2 * j + 2] += 2.0 * R_delta

        # Slack penalty (l1 + tiny l2 regularization for strict convexity)
        H[n_u, n_u] = 20.0
        g[n_u] = rho_psi

        # Attitude-modulated perception weight (also gated off on tight headland turns)
        att_energy = phi ** 2 + theta ** 2 + 0.5 * (phi_dot ** 2 + theta_dot ** 2)
        rho_eff = (self.rho_info / (1.0 + 18.0 * att_energy)) if abs(kappa) < 0.015 else 0.0

        if rho_eff > 1e-6 and info_surrogate is not None:
            # Linearized sonar-footprint prediction over horizon + look-ahead swath reach
            p_free = np.array([x, y], dtype=float)
            F_p = np.zeros((2, n_u))
            for i in range(Np):
                psi0_i = Phi_free[i, 0]
                u0_i = Phi_free[i, 2]
                v0_i = Phi_free[i, 3]
                n_vec = np.array([math.cos(psi0_i), math.sin(psi0_i)])
                np_vec = np.array([-math.sin(psi0_i), math.cos(psi0_i)])
                p_free += self.dt * (n_vec * u0_i + np_vec * v0_i)
                J_p_xi = np.zeros((2, 6))
                J_p_xi[:, 0] = self.dt * (u0_i * np_vec - v0_i * n_vec)
                J_p_xi[:, 2] = self.dt * n_vec
                J_p_xi[:, 3] = self.dt * np_vec
                F_p += J_p_xi @ S_blocks[i]
            # Include terminal heading look-ahead sensitivity (L_swath = 12 m ahead of bow)
            psi_end = Phi_free[-1, 0]
            np_end = np.array([-math.sin(psi_end), math.cos(psi_end)])
            L_swath = 12.0
            J_end = np.zeros((2, 6))
            J_end[:, 0] = L_swath * np_end
            p_eval = p_free + L_swath * np.array([math.cos(psi_end), math.sin(psi_end)])
            F_p = F_p + J_end @ S_blocks[-1]

            if isinstance(info_surrogate, tuple):
                H_I, f_I = info_surrogate
            else:
                H_I, f_I = info_surrogate(p_eval)  # Concave surrogate: H_I <= 0
            # Minimize -rho_eff * (p^T H_I p + f_I^T p)
            H[:n_u, :n_u] += -2.0 * rho_eff * (F_p.T @ H_I @ F_p)
            g[:n_u] += -rho_eff * (F_p.T @ (2.0 * H_I @ p_eval + f_I))

        # Constraints:
        # 1) Box bounds on increments and slack >= 0
        lb = np.zeros(n_z)
        ub = np.zeros(n_z)
        for j in range(Nc):
            lb[2 * j] = -SurveyUSV.dtau_r_max
            ub[2 * j] = SurveyUSV.dtau_r_max
            lb[2 * j + 1] = -SurveyUSV.dtau_u_max
            ub[2 * j + 1] = SurveyUSV.dtau_u_max
        lb[n_u] = 0.0
        ub[n_u] = 1.5  # max slack [rad]

        # 2) Linear inequalities: actuator amplitude, yaw rate |r| <= r_max,
        #    and softened heading bound |psi - psi_d| <= delta_psi_max + s_psi
        A_rows = []
        b_rows = []

        # Actuator amplitude at each control move j = 0..Nc-1
        for j in range(Nc):
            row_r = np.zeros(n_z)
            row_u = np.zeros(n_z)
            for l in range(j + 1):
                row_r[2 * l] = 1.0
                row_u[2 * l + 1] = 1.0
            A_rows.append(row_r); b_rows.append(SurveyUSV.tau_r_max - self.tau_prev[0])
            A_rows.append(-row_r); b_rows.append(SurveyUSV.tau_r_max + self.tau_prev[0])
            A_rows.append(row_u); b_rows.append(SurveyUSV.tau_u_max - self.tau_prev[1])
            A_rows.append(-row_u); b_rows.append(-SurveyUSV.tau_u_min + self.tau_prev[1])

        # Enforce yaw rate and softened heading at every predicted state.
        for i in range(Np):
            # r_i <= r_max, -r_i <= r_max
            row_rm = np.zeros(n_z); row_rm[:n_u] = S_blocks[i, 1, :]
            A_rows.append(row_rm); b_rows.append(SurveyUSV.r_max - Phi_free[i, 1])
            A_rows.append(-row_rm); b_rows.append(SurveyUSV.r_max + Phi_free[i, 1])
            # (psi_i - psi_d) - s_psi <= delta_psi_max
            row_hp = np.zeros(n_z); row_hp[:n_u] = S_blocks[i, 0, :]; row_hp[n_u] = -1.0
            A_rows.append(row_hp); b_rows.append(delta_psi_max - (Phi_free[i, 0] - psi_d_unwrapped))
            # -(psi_i - psi_d) - s_psi <= delta_psi_max
            row_hm = np.zeros(n_z); row_hm[:n_u] = -S_blocks[i, 0, :]; row_hm[n_u] = -1.0
            A_rows.append(row_hm); b_rows.append(delta_psi_max + (Phi_free[i, 0] - psi_d_unwrapped))

        A_ineq = np.array(A_rows)
        b_ineq = np.array(b_rows)

        delta = self._select_control_move(H, g, A_ineq, b_ineq, lb, ub,
                                          Phi_free[0, 1], S_blocks[0, 1, :2])
        command = limit_actuator_command(self.tau_prev, self.tau_prev + delta)
        amplitude_violation = max(0.0, np.max(ACTUATOR_MIN - command), np.max(command - ACTUATOR_MAX))
        slew_violation = max(0.0, np.max(np.abs(command - self.tau_prev) - ACTUATOR_SLEW))
        self.qp_diagnostics["max_executed_amplitude_violation"] = max(
            self.qp_diagnostics["max_executed_amplitude_violation"], float(amplitude_violation))
        self.qp_diagnostics["max_executed_slew_violation"] = max(
            self.qp_diagnostics["max_executed_slew_violation"], float(slew_violation))
        self.tau_prev = command
        tau_r, tau_u = map(float, command)
        solve_ms = (time.perf_counter() - t0) * 1e3
        return tau_u, tau_r, xe, ye, s_next, Np, gamma_bar, solve_ms


# ---------------------------------------------------------------------------
# 8. Baseline controllers
# ---------------------------------------------------------------------------
class MarineBaselines:
    """Internal comparison controllers on the same plant and actuator limits."""

    def __init__(self, kind="fixed_linear", dt=0.05):
        self.kind = kind
        self.dt = dt
        self.y_int = 0.0
        self.u_int = 0.0
        self.psi_int = 0.0
        self.tau_prev = np.array([0.0, 960.0])
        if kind == "fixed_linear":
            self.ndo = SparseKernelNDO(mode="standard_ndo", K_diag=(1.1, 1.0, 1.1), dt=dt)
            self.mpc = PerceptionHierarchicalMPC(dt=dt, rho_info=0.0, adaptive_horizon=False, Np_fixed=10)
            self.mpc.Delta_min = 6.5
            self.mpc.k_Delta = 0.15
            self.mpc.c_w = 0.0
        elif kind == "fixed_nominal":
            self.mpc = PerceptionHierarchicalMPC(dt=dt, rho_info=0.0, adaptive_horizon=False, Np_fixed=8)
            self.mpc.k_Delta = 0.0
            self.mpc.c_w = 0.0
            self.mpc.Delta_min = 8.5

    def step(self, state, path, s_path, u_d, d_meas, az, att):
        t0 = time.perf_counter()
        if self.kind == "fixed_linear":
            d_hat, _, _ = self.ndo.step(state, d_meas, self.tau_prev[1], self.tau_prev[0])
            tau_u, tau_r, xe, ye, s_next, Np, _, _ = self.mpc.step(
                state, path, s_path, u_d, d_hat, az, att
            )
            self.tau_prev = np.array([tau_r, tau_u])
            return tau_u, tau_r, xe, ye, s_next, (time.perf_counter() - t0) * 1e3

        elif self.kind == "fixed_nominal":
            # Nominal static-horizon MPC without disturbance feedforward
            tau_u, tau_r, xe, ye, s_next, Np, _, _ = self.mpc.step(
                state, path, s_path, u_d, np.zeros(3), az, att
            )
            self.tau_prev = np.array([tau_r, tau_u])
            return tau_u, tau_r, xe, ye, s_next, (time.perf_counter() - t0) * 1e3

        elif self.kind == "ilos":
            # ILOS guidance with proportional-integral surge and PID heading control.
            x, y, psi, u, v, r = state
            xp, yp, alpha_p, kappa, sp = path.eval(s_path)
            ca, sa = math.cos(alpha_p), math.sin(alpha_p)
            xe = ca * (x - xp) + sa * (y - yp)
            ye = -sa * (x - xp) + ca * (y - yp)
            U = max(math.hypot(u, v), 0.25)
            Delta = 10.0
            # Integral cross-track state for steady current sideslip compensation
            self.y_int = float(np.clip(self.y_int + self.dt * Delta * ye / (Delta ** 2 + (ye + 0.08 * self.y_int) ** 2), -15.0, 15.0))
            psi_d = wrap_angle(alpha_p - math.atan2(ye + 0.08 * self.y_int, Delta))
            e_psi = wrap_angle(psi - psi_d)
            self.psi_int = float(np.clip(self.psi_int + self.dt * e_psi, -1.5, 1.5))
            self.u_int = float(np.clip(self.u_int + self.dt * (u_d - u), -8.0, 8.0))
            tau_u = float(np.clip(SurveyUSV.d11 * u_d + 720.0 * (u_d - u) + 180.0 * self.u_int,
                                  SurveyUSV.tau_u_min, SurveyUSV.tau_u_max))
            tau_r = float(np.clip(-2800.0 * e_psi - 1650.0 * r - 350.0 * self.psi_int,
                                  -SurveyUSV.tau_r_max, SurveyUSV.tau_r_max))
            Up = max(U * math.cos(wrap_angle(psi - alpha_p)) + 0.8 * xe, 0.0)
            s_next = min(s_path + self.dt * Up / max(sp, 1e-6), path.s_max)
            self.tau_prev = limit_actuator_command(self.tau_prev, np.array([tau_r, tau_u]))
            tau_r, tau_u = map(float, self.tau_prev)
            return tau_u, tau_r, xe, ye, s_next, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
# 9. Bathymetric Reef Field + Online Sparse GP Map + Motion-Coupled MBES
# ---------------------------------------------------------------------------
class BathymetricSurveyField:
    """
    2D coastal reef seabed (240 m x 180 m, depth 11-26 m) with three uncharted reef shoal
    holiday pockets offset laterally from nominal transects, modeled by a smooth online
    sparse-inducing GP bathymetry estimator updated by motion-coupled MBES pings.
    """
    def __init__(self, x_lim=(0.0, 240.0), y_lim=(0.0, 180.0), nx=36, ny=28,
                 ell=15.0, sf2=4.8, sigma0=0.22):
        self.xs = np.linspace(x_lim[0], x_lim[1], nx)
        self.ys = np.linspace(y_lim[0], y_lim[1], ny)
        XX, YY = np.meshgrid(self.xs, self.ys)
        self.grid_pts = np.column_stack([XX.ravel(), YY.ravel()])
        self.shape = (ny, nx)
        self.dx = self.xs[1] - self.xs[0]
        self.dy = self.ys[1] - self.ys[0]
        self.cell_area = self.dx * self.dy
        self.ell = ell
        self.sf2 = sf2
        self.sigma0 = sigma0

        # True seabed topography h_true(x, y): sloping shelf + three off-line reef shoals
        self.h_true = self.depth_true(self.grid_pts)

        # Dense smooth inducing grid Z (17 x 13 = 221 points, spacing ~13.8 m < ell = 15 m)
        zx = np.linspace(x_lim[0] + 6.0, x_lim[1] - 6.0, 17)
        zy = np.linspace(y_lim[0] + 6.0, y_lim[1] - 6.0, 13)
        ZX, ZY = np.meshgrid(zx, zy)
        self.Z = np.column_stack([ZX.ravel(), ZY.ravel()])
        self.M = len(self.Z)
        self.Kzz = self._kernel(self.Z, self.Z) + 1e-4 * np.eye(self.M)
        self.Kzz_inv = np.linalg.inv(self.Kzz)
        self.Kgz = self._kernel(self.grid_pts, self.Z)
        self.prior_var_diag = np.maximum(self.sf2 - np.sum((self.Kgz @ self.Kzz_inv) * self.Kgz, axis=1), 0.0)
        self.reset_map()

    def _kernel(self, A, B):
        d2 = cdist(A, B, "sqeuclidean")
        return self.sf2 * np.exp(-0.5 * d2 / (self.ell ** 2))

    @staticmethod
    def depth_true(pts):
        x, y = pts[:, 0], pts[:, 1]
        base = 19.0 + 0.018 * x - 0.010 * y
        # Three shallow reef shoals, offset 24, 25, and 24 m from y = 20, 80, 140 m.
        shoal1 = -6.8 * np.exp(-((x - 105.0) ** 2 + (y - 44.0) ** 2) / (2.0 * 17.0 ** 2))
        shoal2 = -7.2 * np.exp(-((x - 140.0) ** 2 + (y - 105.0) ** 2) / (2.0 * 18.0 ** 2))
        shoal3 = -6.2 * np.exp(-((x - 100.0) ** 2 + (y - 164.0) ** 2) / (2.0 * 17.0 ** 2))
        return base + shoal1 + shoal2 + shoal3

    def reset_map(self, prior_mean=19.0):
        # Natural-parameter sparse GP posterior initialized from coarse prior chart soundings
        # that leave three high-uncertainty "sonar holiday" pockets over the uncharted reef shoals
        self.prior_mean = prior_mean
        self.Lambda = self.Kzz_inv.copy()
        self.eta_nat = np.zeros(self.M)
        self.Sigma_u = self.Kzz.copy()
        self.mu_u = np.zeros(self.M)
        self.cum_info = 0.0
        rng = np.random.default_rng(123)
        # Coarse prior reconnaissance grid across known sandy banks, excluding the 3 reef holiday zones
        gx_p = np.linspace(12.0, 228.0, 12)
        gy_p = np.linspace(10.0, 170.0, 9)
        PX, PY = np.meshgrid(gx_p, gy_p)
        cand = np.column_stack([PX.ravel(), PY.ravel()])
        hol1 = np.hypot(cand[:, 0] - 105.0, cand[:, 1] - 44.0) < 34.0
        hol2 = np.hypot(cand[:, 0] - 140.0, cand[:, 1] - 105.0) < 36.0
        hol3 = np.hypot(cand[:, 0] - 100.0, cand[:, 1] - 164.0) < 34.0
        prior_pts = cand[~(hol1 | hol2 | hol3)]
        z_p = self.depth_true(prior_pts) + rng.normal(0.0, 0.35, size=len(prior_pts))
        self._assimilate(prior_pts, z_p, np.full(len(prior_pts), 0.35 ** 2), track_info=False)

    def _assimilate(self, pts, depths, noise_vars, track_info=True):
        Kbz = self._kernel(pts, self.Z)
        Phi = Kbz @ self.Kzz_inv
        conditional_cov = self._kernel(pts, pts) - Phi @ Kbz.T
        conditional_cov = 0.5 * (conditional_cov + conditional_cov.T)
        observation_cov = conditional_cov + np.diag(noise_vars)
        observation_factor = np.linalg.cholesky(observation_cov)

        if track_info:
            post_cov = conditional_cov + Phi @ self.Sigma_u @ Phi.T
            noise_scale = 1.0 / np.sqrt(noise_vars)
            info_matrix = np.eye(len(pts)) + noise_scale[:, None] * post_cov * noise_scale
            info_factor = np.linalg.cholesky(0.5 * (info_matrix + info_matrix.T))
            ig = float(np.log(np.diag(info_factor)).sum())
            self.cum_info += ig
        else:
            ig = 0.0

        # Condition within each block of soundings; distinct pings share the
        # inducing posterior and use independent residuals given those variables.
        whitened_features = np.linalg.solve(observation_factor, Phi)
        whitened_depth = np.linalg.solve(observation_factor, depths - self.prior_mean)
        self.Lambda += whitened_features.T @ whitened_features
        self.eta_nat += whitened_features.T @ whitened_depth
        self.Sigma_u = np.linalg.inv(self.Lambda)
        self.mu_u = self.Sigma_u @ self.eta_nat
        return ig

    def ping_mbes(self, state, att, rng, n_beams=9, half_swath_deg=28.0):
        """Simulate multibeam ping with attitude & yaw-rate-dependent measurement noise S(eta, omega)."""
        x, y, psi, u, v, r = state
        phi, theta, phi_dot, theta_dot = att
        h_local = float(self.depth_true(np.array([[x, y]]))[0])
        # Beam angles across swath (displaced by roll phi)
        beam_angs = np.linspace(-math.radians(half_swath_deg), math.radians(half_swath_deg), n_beams)
        eff_angs = beam_angs + phi
        offsets = h_local * np.tan(eff_angs)
        # Cross-track unit vector [-sin(psi), cos(psi)]
        pts = np.column_stack([
            x - offsets * math.sin(psi),
            y + offsets * math.cos(psi),
        ])
        # Motion- and obliquity-dependent measurement variance S(eta, omega)
        obliquity = 1.0 + 1.8 * (np.tan(eff_angs) ** 2)
        motion_factor = 1.0 + 12.0 * (phi ** 2 + theta ** 2) + 8.0 * (phi_dot ** 2 + theta_dot ** 2 + r ** 2)
        noise_vars = (self.sigma0 ** 2) * obliquity * motion_factor
        z_true = self.depth_true(pts)
        z_meas = z_true + rng.normal(0.0, np.sqrt(noise_vars))
        ig = self._assimilate(pts, z_meas, noise_vars, track_info=True)
        return ig

    def evaluate_map(self):
        """Return posterior mean, posterior variance, Depth RMSE, IMSE, and high-confidence coverage."""
        Phi_g = self.Kgz @ self.Kzz_inv
        mu_g = self.prior_mean + Phi_g @ self.mu_u
        var_g = np.maximum(self.prior_var_diag + np.sum((Phi_g @ self.Sigma_u) * Phi_g, axis=1), 1e-4)
        rmse = float(np.sqrt(np.mean((mu_g - self.h_true) ** 2)))
        imse = float(np.mean(var_g))  # Area-normalized IMSE [m^2]
        cov = float(np.mean(np.sqrt(var_g) < 0.70))  # fraction of seabed with sigma_f < 0.70 m
        return mu_g.reshape(self.shape), var_g.reshape(self.shape), rmse, imse, cov

    def lateral_corridor_offset(self, p_nom, alpha_p, rho_eff, y_cor=18.0):
        """
        Compute bounded cross-track perception offset delta_y_perc in [-y_cor, +y_cor] by maximizing
        the posterior epistemic variance along the cross-track normal within the safe survey corridor.
        """
        n_perp = np.array([-math.sin(alpha_p), math.cos(alpha_p)])
        # Sample 13 candidate lateral offsets across [-y_cor, y_cor]
        offsets = np.linspace(-y_cor, y_cor, 13)
        pts = p_nom[None, :] + offsets[:, None] * n_perp[None, :]
        # Restrict inside interior survey zone so edge boundary variance never pulls vessel out
        in_box = (pts[:, 0] >= 18.0) & (pts[:, 0] <= 222.0) & (pts[:, 1] >= 12.0) & (pts[:, 1] <= 172.0)
        k = self._kernel(pts, self.Z)
        phi_q = k @ self.Kzz_inv
        var_q = np.maximum(self.sf2 - np.sum((phi_q @ self.Kzz) * phi_q, axis=1) +
                           np.sum((phi_q @ self.Sigma_u) * phi_q, axis=1), 1e-4)
        var_q = np.where(in_box, var_q, 0.0)
        # Trade off epistemic variance gain against quadratic lateral deviation cost
        # Higher rho_eff permits larger excursion toward high-uncertainty reef pockets
        score = rho_eff * var_q - 1.2 * (offsets ** 2)
        best_idx = int(np.argmax(score))
        return float(offsets[best_idx])

    def local_concave_surrogate(self, p_query, radius=26.0):
        """
        Construct locally concave quadratic surrogate tilde_I(p) = p^T H_I p + f_I^T p + c_I
        with H_I <= 0 around p_query from the current GP posterior variance field.
        """
        # Evaluate posterior variance gradient at p_query using finite differences
        def var_at(pt):
            k = self._kernel(pt.reshape(1, 2), self.Z)
            phi_q = k @ self.Kzz_inv
            v = self.sf2 - float((phi_q @ self.Kzz @ phi_q.T)[0, 0]) + float((phi_q @ self.Sigma_u @ phi_q.T)[0, 0])
            return max(v, 1e-4)

        eps = 4.0
        v0 = var_at(p_query)
        vx_p = var_at(p_query + np.array([eps, 0.0]))
        vx_m = var_at(p_query - np.array([eps, 0.0]))
        vy_p = var_at(p_query + np.array([0.0, eps]))
        vy_m = var_at(p_query - np.array([0.0, eps]))
        grad_I = np.array([(vx_p - vx_m) / (2.0 * eps), (vy_p - vy_m) / (2.0 * eps)])

        # Conservative negative semi-definite Hessian H_I = -L_curv * I (ensures QP convexity)
        L_curv = 0.004
        H_I = -L_curv * np.eye(2)
        f_I = grad_I - 2.0 * (H_I @ p_query)
        return H_I, f_I


# ---------------------------------------------------------------------------
# 10. Run All Four Simulation Benchmarks
# ---------------------------------------------------------------------------
class AppliedCommandAudit:
    """Check final plant inputs independently of the QP acceptance check."""

    def __init__(self):
        self.samples = 0
        self.max_surge_step_N = 0.0
        self.max_yaw_step_Nm = 0.0
        self.max_sampled_yaw_rate_deg_s = 0.0
        self.yaw_rate_excursions = 0

    def record(self, surge, yaw, previous_surge, previous_yaw, yaw_rate):
        surge_step = abs(surge - previous_surge)
        yaw_step = abs(yaw - previous_yaw)
        tolerance = 1e-8
        if not (
            SurveyUSV.tau_u_min - tolerance <= surge <= SurveyUSV.tau_u_max + tolerance
            and abs(yaw) <= SurveyUSV.tau_r_max + tolerance
            and surge_step <= SurveyUSV.dtau_u_max + tolerance
            and yaw_step <= SurveyUSV.dtau_r_max + tolerance
            and math.isfinite(yaw_rate)
        ):
            raise RuntimeError(
                f"Invalid plant input at sample {self.samples}: surge={surge:g}, yaw={yaw:g}, "
                f"surge step={surge_step:g}, yaw step={yaw_step:g}, yaw rate={yaw_rate:g}"
            )
        self.samples += 1
        self.max_surge_step_N = max(self.max_surge_step_N, surge_step)
        self.max_yaw_step_Nm = max(self.max_yaw_step_Nm, yaw_step)
        yaw_rate_deg = abs(math.degrees(yaw_rate))
        self.max_sampled_yaw_rate_deg_s = max(self.max_sampled_yaw_rate_deg_s, yaw_rate_deg)
        self.yaw_rate_excursions += int(yaw_rate_deg > 25.0 + tolerance)


def run_experiment_1():
    """Experiment 1: Curved-path tracking & disturbance rejection (Scenario 1)."""
    print("Running Experiment 1: Curved-Path Tracking & Disturbance Rejection...", flush=True)
    dt = 0.05
    T = 180.0
    N = int(T / dt)
    t_arr = np.arange(N) * dt
    path = CurvedSurveyPath()
    init_state = np.array([0.0, 28.0, -0.35, 2.5, 0.0, 0.0], dtype=float)
    u_d = SurveyUSV.U_ref
    steady_start = 28.0  # Capture phase: 0-28 s; steady tracking window: 28-180 s

    methods = {
        "Proposed (HI-MPC+SK-NDO)": "proposed",
        "Fixed MPC + linear NDO": "fixed_linear",
        "Nominal fixed MPC": "fixed_nominal",
        "ILOS + PI/PID": "ilos",
        "Matched adaptive MPC + linear NDO": "matched_linear",
    }
    traces = {}
    metrics = {}

    for name, key in methods.items():
        state = init_state.copy()
        s_path = 0.0
        imu = CausalImuResidual(dt, seed=7, force_noise_std=(6.0, 8.0, 8.0))
        if key in ("proposed", "matched_linear"):
            ctrl = PerceptionHierarchicalMPC(dt=dt, rho_info=0.0, adaptive_horizon=True)
            obs = SparseKernelNDO(mode="event" if key == "proposed" else "standard_ndo", dt=dt)
        else:
            ctrl = MarineBaselines(kind=key, dt=dt)
            obs = None

        xs, ys, xes, yes = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        d_true_log = np.zeros((N, 3))
        d_hat_log = np.zeros((N, 3))
        tau_u_log, tau_r_log = np.zeros(N), np.zeros(N)
        solve_ms_log = np.zeros(N)
        mech_energy = 0.0
        dist_traveled = 0.0
        tau_u_prev, tau_r_prev = 960.0, 0.0
        applied = AppliedCommandAudit()

        for k in range(N):
            t = t_arr[k]
            d_ext, az, att = multi_harmonic_disturbance(t)
            d_lumped = SurveyUSV.true_lumped_disturbance(state, d_ext)
            d_meas = imu.sample(state, tau_u_prev, tau_r_prev)

            if obs is not None:
                d_hat, obs_ms, _ = obs.step(state, d_meas, tau_u_prev, tau_r_prev)
                tau_u, tau_r, xe, ye, s_path, _, _, mpc_ms = ctrl.step(
                    state, path, s_path, u_d, d_hat, az, att
                )
                solve_ms = obs_ms + mpc_ms
                d_hat_log[k] = d_hat
            else:
                tau_u, tau_r, xe, ye, s_path, solve_ms = ctrl.step(
                    state, path, s_path, u_d, d_meas, az, att
                )

            prev_xy = state[:2].copy()
            state, (tau_u_act, tau_r_act) = SurveyUSV.step(state, tau_u, tau_r, d_ext, dt)
            applied.record(tau_u_act, tau_r_act, tau_u_prev, tau_r_prev, state[5])
            tau_u_prev, tau_r_prev = tau_u_act, tau_r_act

            xs[k], ys[k] = state[0], state[1]
            xes[k], yes[k] = xe, ye
            d_true_log[k] = d_lumped
            tau_u_log[k], tau_r_log[k] = tau_u_act, tau_r_act
            solve_ms_log[k] = solve_ms
            if t >= steady_start:
                mech_energy += (abs(tau_u_act * state[3]) + abs(tau_r_act * state[5])) * dt
                dist_traveled += float(np.linalg.norm(state[:2] - prev_xy))

        mask = t_arr >= steady_start
        e_mech_kj_km = (mech_energy / 1000.0) / max(dist_traveled / 1000.0, 1e-6)
        tau_r_rms = float(np.sqrt(np.mean(tau_r_log[mask] ** 2)))
        metrics[name] = {
            "MAE_xe_m": round(float(np.mean(np.abs(xes[mask]))), 3),
            "Max_xe_m": round(float(np.max(np.abs(xes[mask]))), 3),
            "MAE_ye_m": round(float(np.mean(np.abs(yes[mask]))), 3),
            "Max_ye_m": round(float(np.max(np.abs(yes[mask]))), 3),
            "E_mech_kJ_km": round(float(e_mech_kj_km), 1),
            "tau_r_rms_Nm": round(tau_r_rms, 1),
            "Mean_control_ms": round(float(np.mean(solve_ms_log[mask])), 2),
            "applied": vars(applied),
            "qp": dict(getattr(getattr(ctrl, "mpc", ctrl), "qp_diagnostics", {})),
        }
        traces[name] = {
            "t": t_arr, "x": xs, "y": ys, "xe": xes, "ye": yes,
            "d_true": d_true_log, "d_hat": d_hat_log,
        }

    # --- Plot Fig 1: Path Following ---
    s_ref = np.linspace(0.0, 520.0, 1000)
    ref_xy = np.array([path.eval(s)[:2] for s in s_ref])

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    ax.plot(ref_xy[:, 0], ref_xy[:, 1], "k-", lw=1.8, label="Reference path", zorder=5)
    styles = {
        "Proposed (HI-MPC+SK-NDO)": ("#0072B2", "-", 1.6),
        "Fixed MPC + linear NDO": ("#009E73", "--", 1.35),
        "Nominal fixed MPC": ("#D55E00", "-.", 1.35),
        "ILOS + PI/PID": ("#CC79A7", ":", 1.5),
    }
    for name, (col, ls, lw) in styles.items():
        tr = traces[name]
        ax.plot(tr["x"], tr["y"], color=col, linestyle=ls, lw=lw, label=name)
    from matplotlib.patches import Rectangle
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    ax.set_xlim(-8, 518)
    ax.set_ylim(-68, 88)
    ax.grid(True)
    ax.legend(loc="lower left", ncol=2, fontsize=7.8, frameon=True, framealpha=0.92)

    # Subtle zoom-region indicator boxes on main trajectory
    ax.add_patch(Rectangle((0, 0), 52, 32, fill=False, ec="#666666", lw=0.75, ls="--", zorder=6))
    ax.add_patch(Rectangle((332, -53.5), 54, 17.5, fill=False, ec="#666666", lw=0.75, ls="--", zorder=6))

    # Capture-phase inset
    ax_in1 = ax.inset_axes([0.27, 0.64, 0.26, 0.28])
    ax_in1.plot(ref_xy[:, 0], ref_xy[:, 1], "k-", lw=1.4, zorder=5)
    for name, (col, ls, lw) in styles.items():
        tr = traces[name]
        ax_in1.plot(tr["x"], tr["y"], color=col, linestyle=ls, lw=1.15)
    ax_in1.set_xlim(0, 52)
    ax_in1.set_ylim(0, 32)
    ax_in1.set_title("Capture phase", fontsize=8.0, pad=2.5)
    ax_in1.tick_params(labelsize=7.5)
    ax_in1.grid(True, alpha=0.3)

    # High-curvature bend inset (peak |kappa| at x=358.5, y=-51.0)
    ax_in2 = ax.inset_axes([0.58, 0.64, 0.26, 0.28])
    ax_in2.plot(ref_xy[:, 0], ref_xy[:, 1], "k-", lw=1.4, zorder=5)
    for name, (col, ls, lw) in styles.items():
        tr = traces[name]
        ax_in2.plot(tr["x"], tr["y"], color=col, linestyle=ls, lw=1.15)
    ax_in2.set_xlim(332, 386)
    ax_in2.set_ylim(-53.5, -36.0)
    ax_in2.set_title("High-curvature bend", fontsize=8.0, pad=2.5)
    ax_in2.tick_params(labelsize=7.5)
    ax_in2.grid(True, alpha=0.3)

    fig.savefig(os.path.join(FIG_DIR, "fig_sim_path.pdf"), bbox_inches="tight")
    plt.close(fig)

    # --- Plot Fig 2: Along-Track & Cross-Track Errors (unified 0-180 s window) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 5.15), sharex=True)
    for name, (col, ls, lw) in styles.items():
        tr = traces[name]
        ax1.plot(tr["t"], tr["xe"], color=col, linestyle=ls, lw=lw, label=name)
        ax2.plot(tr["t"], tr["ye"], color=col, linestyle=ls, lw=lw, label=name)

    ax1.set_ylim(-1.2, 16.4)
    ax2.set_ylim(-2.2, 16.4)
    ax1.axvline(steady_start, color="gray", ls=":", lw=1.0)
    ax2.axvline(steady_start, color="gray", ls=":", lw=1.0)
    ax1.text(steady_start + 2.5, 6.2, "Steady window", fontsize=8.0, color="#555555", va="center", ha="left")
    ax1.set_ylabel(r"Along-track error $x_e$ (m)")
    ax2.set_ylabel(r"Cross-track error $y_e$ (m)")
    ax2.set_xlabel("Time (s)")
    ax1.grid(True); ax2.grid(True)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=8.0)

    # Steady-state error insets (t in [80, 130] s)
    in1 = ax1.inset_axes([0.55, 0.33, 0.42, 0.37])
    in2 = ax2.inset_axes([0.55, 0.33, 0.42, 0.45])
    m_z = (t_arr >= 80.0) & (t_arr <= 130.0)
    for name, (col, ls, lw) in styles.items():
        tr = traces[name]
        in1.plot(t_arr[m_z], tr["xe"][m_z], color=col, linestyle=ls, lw=1.05)
        in2.plot(t_arr[m_z], tr["ye"][m_z], color=col, linestyle=ls, lw=1.05)
    in1.set_xlim(80, 130); in1.grid(True, alpha=0.3); in1.tick_params(labelsize=7.5)
    in1.set_title(r"Steady-window $x_e$ (80–130 s)", fontsize=7.8, pad=2.5)
    in2.set_xlim(80, 130); in2.grid(True, alpha=0.3); in2.tick_params(labelsize=7.5)
    in2.set_title(r"Steady-window $y_e$ (80–130 s)", fontsize=7.8, pad=2.5)

    fig.savefig(os.path.join(FIG_DIR, "fig_sim_errors.pdf"), bbox_inches="tight")
    plt.close(fig)

    # --- Plot Fig 3: Disturbance Estimation (d vs d_hat + residual) ---
    tr_p = traces["Proposed (HI-MPC+SK-NDO)"]
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 5.2), sharex=True, width_ratios=[1.4, 1])
    labels_d = [r"$d_u,\,\hat{d}_u$ (N)", r"$d_v,\,\hat{d}_v$ (N)", r"$d_r,\,\hat{d}_r$ (N$\cdot$m)"]
    labels_err = [r"$\hat{d}_u-d_u$ (N)", r"$\hat{d}_v-d_v$ (N)", r"$\hat{d}_r-d_r$ (N$\cdot$m)"]
    for idx, (ax, residual_ax) in enumerate(axes):
        ax.plot(t_arr, tr_p["d_true"][:, idx], "k-", lw=1.4, label="True lumped disturbance")
        ax.plot(t_arr, tr_p["d_hat"][:, idx], color="#0072B2", ls="--", lw=1.35, label="SK-NDO estimate")
        ax.set_ylabel(labels_d[idx])
        ax.grid(True)
        residual_ax.plot(t_arr, tr_p["d_hat"][:, idx] - tr_p["d_true"][:, idx],
                         color="#0072B2", lw=1.0)
        residual_ax.axhline(0.0, color="gray", lw=0.7)
        residual_ax.set_ylabel(labels_err[idx])
        residual_ax.grid(True)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7.0, frameon=True)
            residual_ax.set_title("Estimation error")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_sim_disturbance.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Also compute disturbance estimation RMSE over steady window
    e_d = tr_p["d_hat"][t_arr >= steady_start] - tr_p["d_true"][t_arr >= steady_start]
    metrics["SK_NDO_RMSE"] = {
        "du_N": round(float(np.sqrt(np.mean(e_d[:, 0] ** 2))), 1),
        "dv_N": round(float(np.sqrt(np.mean(e_d[:, 1] ** 2))), 1),
        "dr_Nm": round(float(np.sqrt(np.mean(e_d[:, 2] ** 2))), 1),
    }
    return metrics


def run_experiment_2(wave_seed=101, imu_seed=202, make_plot=True):
    """Compare horizons under paired Sea State 4 forcing and acceleration noise."""
    print(f"Running Experiment 2: horizon comparison, wave seed {wave_seed}...", flush=True)
    dt = 0.05
    T = 160.0
    N = int(T / dt)
    t_arr = np.arange(N) * dt
    path = CurvedSurveyPath()
    # Two synthetic hazard points offset in world y, rather than along path normals.
    hx1, hy1, _, _, _ = path.eval(145.0)
    hx2, hy2, _, _, _ = path.eval(310.0)
    hazards = np.array([[hx1, hy1 + 14.0], [hx2, hy2 - 14.0]])
    env = JonswapEnvironment(Hs=2.0, Tp=7.0, gamma=3.3, seed=wave_seed)
    init_state = np.array([0.0, 8.0, 0.25, 2.8, 0.0, 0.0], dtype=float)
    steady_start = 15.0

    # Warm up solver and numerical libraries before measuring the reference realization.
    _warm_ctrl = PerceptionHierarchicalMPC(dt=dt, rho_info=0.0, adaptive_horizon=False, Np_fixed=10)
    for _ in range(40):
        _warm_ctrl.step(init_state, path, 0.0, SurveyUSV.U_ref, np.zeros(3), 0.0, (0, 0, 0, 0))

    configs = {
        "Fixed Np=8": dict(adaptive_horizon=False, Np_fixed=8),
        "Fixed Np=16": dict(adaptive_horizon=False, Np_fixed=16),
        "Adaptive Np in [6,18]": dict(adaptive_horizon=True, Np_min=6, Np_max=18),
    }
    results = {}
    logs = {}
    for label, cfg in configs.items():
        imu = CausalImuResidual(dt, seed=imu_seed, force_noise_std=(7.0, 9.0, 9.0))
        state = init_state.copy()
        s_path = 0.0
        ctrl = PerceptionHierarchicalMPC(dt=dt, rho_info=0.0, **cfg)
        obs = SparseKernelNDO(mode="event", dt=dt)

        yes = np.zeros(N)
        nps = np.zeros(N)
        kappas = np.zeros(N)
        gbars = np.zeros(N)
        dobs_arr = np.zeros(N)
        lat_ms = np.zeros(N)
        mech_e = 0.0
        dist_tr = 0.0
        tau_u_prev, tau_r_prev = 960.0, 0.0
        applied = AppliedCommandAudit()

        for k in range(N):
            t = t_arr[k]
            d_ext, az, att = env.eval(t)
            d_meas = imu.sample(state, tau_u_prev, tau_r_prev)
            d_obs = float(np.min(np.linalg.norm(hazards - state[:2], axis=1)))
            _, _, _, kap, _ = path.eval(s_path)

            d_hat, obs_ms, _ = obs.step(state, d_meas, tau_u_prev, tau_r_prev)
            tau_u, tau_r, xe, ye, s_path, Np, gbar, mpc_ms = ctrl.step(
                state, path, s_path, SurveyUSV.U_ref, d_hat, az, att, d_obs=d_obs
            )
            prev_xy = state[:2].copy()
            state, (tau_u_act, tau_r_act) = SurveyUSV.step(state, tau_u, tau_r, d_ext, dt)
            applied.record(tau_u_act, tau_r_act, tau_u_prev, tau_r_prev, state[5])
            tau_u_prev, tau_r_prev = tau_u_act, tau_r_act

            yes[k] = ye
            nps[k] = Np
            kappas[k] = abs(kap)
            gbars[k] = gbar
            dobs_arr[k] = d_obs
            lat_ms[k] = obs_ms + mpc_ms
            if t >= steady_start:
                mech_e += (abs(tau_u_act * state[3]) + abs(tau_r_act * state[5])) * dt
                dist_tr += float(np.linalg.norm(state[:2] - prev_xy))

        mask = t_arr >= steady_start
        results[label] = {
            "MAE_ye_m": round(float(np.mean(np.abs(yes[mask]))), 3),
            "Max_ye_m": round(float(np.max(np.abs(yes[mask]))), 3),
            "E_mech_kJ_km": round(float((mech_e / 1000.0) / max(dist_tr / 1000.0, 1e-6)), 1),
            "Mean_Np": round(float(np.mean(nps[mask])), 1),
            "Np_min_observed": int(nps.min()),
            "Np_max_observed": int(nps.max()),
            "Mean_ms": round(float(np.mean(lat_ms[mask])), 2),
            "P95_ms": round(float(np.percentile(lat_ms[mask], 95)), 2),
            "Max_ms": round(float(np.max(lat_ms[mask])), 2),
            "applied": vars(applied),
            "qp": dict(ctrl.qp_diagnostics),
        }
        logs[label] = {"ye": yes, "Np": nps, "kappa": kappas, "gbar": gbars, "dobs": dobs_arr, "lat": lat_ms}

    if not make_plot:
        return results

    # --- Adaptive horizon, cross-track error, and controller runtime ---
    fig = plt.figure(figsize=(7.0, 5.8))
    gs = GridSpec(3, 1, height_ratios=[1.05, 1.0, 0.95], hspace=0.32)

    ax1 = fig.add_subplot(gs[0])
    la = logs["Adaptive Np in [6,18]"]
    ax1.step(t_arr, la["Np"], where="post", color="#0072B2", lw=1.6, label=r"Realized horizon $N_p(k)$")
    ax1.set_ylabel(r"Horizon $N_p(k)$")
    ax1.set_ylim(4, 20)
    ax1.grid(True)
    ax1_r = ax1.twinx()
    ax1_r.plot(t_arr, la["gbar"], color="#E69F00", ls="--", lw=1.15, alpha=0.85, label="0.333 Hz acceleration cue")
    ax1_r.plot(t_arr, np.clip((38.0 - la["dobs"]) / 38.0, 0.0, 1.0), color="#D55E00", ls=":", lw=1.3, label=r"Hazard cue $(d_{\rm th}-d_{\rm obs})_+/d_{\rm th}$")
    ax1_r.set_ylabel("Normalized cue")
    ax1_r.set_ylim(-0.05, 1.15)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", ncol=3, fontsize=7.6, frameon=True)

    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(t_arr, logs["Fixed Np=8"]["ye"], color="#D55E00", ls="-.", lw=1.25, label=r"Fixed $N_p=8$")
    ax2.plot(t_arr, logs["Fixed Np=16"]["ye"], color="#009E73", ls="--", lw=1.25, label=r"Fixed $N_p=16$")
    ax2.plot(t_arr, logs["Adaptive Np in [6,18]"]["ye"], color="#0072B2", ls="-", lw=1.5, label=r"Adaptive $N_p(k)\in[6,18]$")
    ax2.set_ylabel(r"Cross-track $y_e$ (m)")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True)
    ax2.legend(loc="upper right", ncol=3, fontsize=8, frameon=True)

    ax3 = fig.add_subplot(gs[2])
    bp_data = [logs[k]["lat"][t_arr >= steady_start] for k in configs.keys()]
    bp = ax3.boxplot(bp_data, tick_labels=[r"Fixed $N_p=8$", r"Fixed $N_p=16$", r"Adaptive $N_p(k)$"],
                     orientation="horizontal", patch_artist=True, showfliers=False, widths=0.55)
    colors_bp = ["#F4A582", "#A6DBA0", "#92C5DE"]
    for patch, c in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(c)
    ax3.set_xlabel("Per-cycle control + observer runtime (ms, desktop Python reference)")
    ax3.grid(True, axis="x")

    fig.savefig(os.path.join(FIG_DIR, "fig_sim_horizon.pdf"), bbox_inches="tight")
    plt.close(fig)
    return results


def run_experiment_3():
    """Compare observer update schedules under paired changes in wave and load forcing."""
    print("Running Experiment 3: Switching Sea-State Observer Ablation (5 seeds)...", flush=True)
    dt = 0.05
    T = 120.0  # 0-40s SS2 (train/nominal), 40-80s SS4 (OOD), 80-120s SS2 (return/forgetting test)
    N = int(T / dt)
    t_arr = np.arange(N) * dt
    path = CurvedSurveyPath()
    seeds = [11, 22, 33, 44, 55]
    freeze_time = 35.0
    modes = {
        "Offline Kernel-NDO": "offline",
        "Online Kernel-NDO (20 Hz)": "online",
        "Proposed Event-Triggered SK-NDO": "event",
    }

    summary = {}
    sample_traces = {}
    for label, mode in modes.items():
        mae_all, mae_b, mae_c, d_rmse_b, upd_hz, comp_ms = [], [], [], [], [], []
        d_rmse_by_axis, full_update_counts = [], []
        diagnostics_by_seed = []
        for s_idx, seed in enumerate(seeds):
            imu = CausalImuResidual(dt, seed=seed + 1000, force_noise_std=(6.0, 8.0, 8.0))
            env_ss2 = JonswapEnvironment(Hs=0.45, Tp=4.2, current_force=(60.0, 80.0, 45.0), seed=seed)
            env_ss4 = JonswapEnvironment(Hs=2.1, Tp=7.0, current_force=(360.0, 420.0, 320.0), seed=seed + 500)
            state = np.array([0.0, 4.0, 0.25, 2.8, 0.0, 0.0], dtype=float)
            s_path = 0.0
            ctrl = PerceptionHierarchicalMPC(dt=dt, rho_info=0.0, adaptive_horizon=True)
            obs = SparseKernelNDO(mode=mode, K_diag=(1.3, 1.2, 1.3), eta=22.0,
                                  sigma_w=0.12, lambda_p=0.25, sigma_n=1.25,
                                  delta_th=52.0 / 1500.0, ddelta_th=140.0 / 1500.0, dt=dt)

            yes = np.zeros(N)
            errors = np.zeros((N, 3))
            obs_times = np.zeros(N)
            update_cycles = np.zeros(N, dtype=bool)
            tau_u_prev, tau_r_prev = 960.0, 0.0
            applied = AppliedCommandAudit()

            for k in range(N):
                t = t_arr[k]
                if mode == "offline" and t >= freeze_time:
                    obs.freeze_for_offline()
                if 40.0 <= t < 80.0:
                    d_ext, az, att = env_ss4.eval(t)
                else:
                    d_ext, az, att = env_ss2.eval(t)
                d_lumped = SurveyUSV.true_lumped_disturbance(state, d_ext)
                d_meas = imu.sample(state, tau_u_prev, tau_r_prev)
                d_hat, o_ms, updated = obs.step(state, d_meas, tau_u_prev, tau_r_prev)
                tau_u, tau_r, xe, ye, s_path, _, _, _ = ctrl.step(
                    state, path, s_path, SurveyUSV.U_ref, d_hat, az, att
                )
                state, (tau_u_act, tau_r_act) = SurveyUSV.step(state, tau_u, tau_r, d_ext, dt)
                applied.record(tau_u_act, tau_r_act, tau_u_prev, tau_r_prev, state[5])
                tau_u_prev, tau_r_prev = tau_u_act, tau_r_act
                yes[k] = ye
                errors[k] = d_hat - d_lumped
                obs_times[k] = o_ms
                update_cycles[k] = updated

            m_all = t_arr >= 12.0
            m_b = (t_arr >= 44.0) & (t_arr < 80.0)
            m_c = t_arr >= 84.0
            m_updates = t_arr >= freeze_time
            ed_norms = np.linalg.norm(errors / DISTURBANCE_SCALE, axis=1)
            mae_all.append(float(np.mean(np.abs(yes[m_all]))))
            mae_b.append(float(np.mean(np.abs(yes[m_b]))))
            mae_c.append(float(np.mean(np.abs(yes[m_c]))))
            d_rmse_b.append(float(np.sqrt(np.mean(ed_norms[m_b] ** 2))))
            d_rmse_by_axis.append(np.sqrt(np.mean(errors[m_b] ** 2, axis=0)))
            upd_hz.append(np.count_nonzero(update_cycles[m_updates]) / (T - freeze_time))
            full_update_counts.append(int(np.count_nonzero(update_cycles)))
            comp_ms.append(float(np.mean(obs_times[m_all])))
            diagnostics_by_seed.append({
                "seed": seed, "MAE_ye_overall_m": mae_all[-1],
                "MAE_ye_phase_B_m": mae_b[-1], "MAE_ye_phase_C_m": mae_c[-1],
                "normalized_RMSE_phase_B": d_rmse_b[-1],
                "normalized_RMSE_phase_C": float(np.sqrt(np.mean(ed_norms[m_c] ** 2))),
                "normalized_peak_first_4s_B": float(ed_norms[(t_arr >= 40.0) & (t_arr < 44.0)].max()),
                "normalized_peak_first_4s_C": float(ed_norms[(t_arr >= 80.0) & (t_arr < 84.0)].max()),
                "updates_per_second_after_freeze": float(upd_hz[-1]),
                "applied": vars(applied), "qp": dict(ctrl.qp_diagnostics),
            })
            if s_idx == 0:
                sample_traces[label] = {"ye": yes, "ed": ed_norms}

        axis_means = np.mean(d_rmse_by_axis, axis=0)
        axis_deviations = np.std(d_rmse_by_axis, axis=0, ddof=1)
        summary[label] = {
            "MAE_ye_overall": f"{np.mean(mae_all):.3f} ± {np.std(mae_all, ddof=1):.3f}",
            "MAE_ye_SS4_OOD": f"{np.mean(mae_b):.3f} ± {np.std(mae_b, ddof=1):.3f}",
            "MAE_ye_SS2_return": f"{np.mean(mae_c):.3f} ± {np.std(mae_c, ddof=1):.3f}",
            "Dist_RMSE_SS4": f"{np.mean(d_rmse_b):.4f} ± {np.std(d_rmse_b, ddof=1):.4f}",
            "Dist_RMSE_SS4_per_axis": {
                key: f"{axis_mean:.1f} ± {axis_sd:.1f}"
                for key, axis_mean, axis_sd in zip(
                    ("du_N", "dv_N", "dr_Nm"), axis_means, axis_deviations
                )
            },
            "Update_Hz": f"{np.mean(upd_hz):.1f} ± {np.std(upd_hz, ddof=1):.1f}",
            "Updates_full_run": full_update_counts,
            "Obs_time_ms": f"{np.mean(comp_ms):.3f} ± {np.std(comp_ms, ddof=1):.3f}",
            "diagnostics_by_seed": diagnostics_by_seed,
        }

    # --- Plot Fig 5: Switching Sea-State Ablation ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 4.7), sharex=True)
    col_map = {
        "Offline Kernel-NDO": ("#D55E00", "-.", 1.3),
        "Online Kernel-NDO (20 Hz)": ("#009E73", "--", 1.3),
        "Proposed Event-Triggered SK-NDO": ("#0072B2", "-", 1.55),
    }
    for ax in (ax1, ax2):
        ax.axvspan(40, 80, color="#FEE0D2", alpha=0.38, zorder=0)
    for label, (col, ls, lw) in col_map.items():
        ax1.plot(t_arr, sample_traces[label]["ed"], color=col, ls=ls, lw=lw, label=label)
        ax2.plot(t_arr, np.abs(sample_traces[label]["ye"]), color=col, ls=ls, lw=lw, label=label)
    ax1.text(20, ax1.get_ylim()[1] * 0.87, "Phase A: SS2", fontsize=8.3, ha="center")
    ax1.text(60, ax1.get_ylim()[1] * 0.87, "Phase B: SS4, higher loads", fontsize=8.3, ha="center", color="#99000D")
    ax1.text(100, ax1.get_ylim()[1] * 0.87, "Phase C: Return SS2", fontsize=8.3, ha="center")
    ax1.set_ylabel("Normalized disturbance error norm")
    ax2.set_ylabel(r"$|y_e|$ (m)")
    ax2.set_xlabel("Time (s)")
    ax1.grid(True); ax2.grid(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, fontsize=7.8, frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_sim_ablation.pdf"), bbox_inches="tight")
    plt.close(fig)
    paired = {}
    periodic = summary["Online Kernel-NDO (20 Hz)"]["diagnostics_by_seed"]
    triggered = summary["Proposed Event-Triggered SK-NDO"]["diagnostics_by_seed"]
    # Enumerate all ordered bootstrap samples of the five paired seeds.
    resamples = np.indices((len(seeds),) * len(seeds)).reshape(len(seeds), -1).T
    for key in ("MAE_ye_phase_B_m", "normalized_RMSE_phase_B",
                "normalized_RMSE_phase_C", "updates_per_second_after_freeze"):
        differences = np.asarray([a[key] - b[key] for a, b in zip(triggered, periodic)])
        bounds = np.percentile(np.mean(differences[resamples], axis=1), [2.5, 97.5])
        paired[key] = {"event_minus_periodic": differences.tolist(),
                       "mean": float(differences.mean()), "percentile_95": bounds.tolist()}
    return summary, {"seeds": seeds, "ordered_bootstrap_resamples": len(resamples),
                     "event_minus_periodic": paired}


def run_experiment_4():
    """Compare survey weights at the same elapsed time and number of MBES pings."""
    print("Running Experiment 4: Perception-Coupled Bathymetric Survey & rho Ablation...", flush=True)
    dt = 0.05
    ping_every = 10  # 2 Hz MBES pings (every 0.5 s)
    path = SurveyTransectPath(width=190.0, spacing=60.0, n_legs=3)  # y = 20, 80, 140 m
    field = BathymetricSurveyField()
    rhos = [0.0, 40.0, 110.0, 220.0, 450.0]
    imse_threshold = 0.25  # target area-averaged epistemic variance [m^2]
    profiles = {rho: (rho, rho) for rho in rhos}
    profiles.update({"guidance_only": (220.0, 0.0), "qp_only": (0.0, 220.0)})

    survey_runs = {}

    for profile, (guidance_rho, qp_rho) in profiles.items():
        field.reset_map()
        env = JonswapEnvironment(Hs=1.0, Tp=5.5, current_force=(95.0, 120.0, 75.0), seed=303)
        rng_mbes = np.random.default_rng(777)
        imu = CausalImuResidual(dt, seed=888, force_noise_std=(5.0, 7.0, 7.0))
        ctrl = PerceptionHierarchicalMPC(dt=dt, rho_info=qp_rho, adaptive_horizon=True, survey_policy=True)
        obs = SparseKernelNDO(mode="event", dt=dt)

        state = np.array([20.0, 20.0, 0.0, 2.8, 0.0, 0.0], dtype=float)
        s_path = 0.0
        T_max = 265.0
        N_max = int(T_max / dt)
        tau_u_prev, tau_r_prev = 960.0, 0.0
        applied = AppliedCommandAudit()

        traj_x, traj_y, ye_list = [], [], []
        t_hist, imse_hist, rmse_hist, cov_hist, info_hist = [], [], [], [], []
        variance_maps = []
        T_eps = None
        cached_surr = None
        y_perc_filt = 0.0

        for k in range(N_max):
            t = k * dt
            # Use the same pre-step state for the track marker and each ping.
            traj_x.append(state[0])
            traj_y.append(state[1])
            d_ext, az, att = env.eval(t)
            d_meas = imu.sample(state, tau_u_prev, tau_r_prev)
            phi, theta, phi_dot, theta_dot = att
            att_energy = phi ** 2 + theta ** 2 + 0.5 * (phi_dot ** 2 + theta_dot ** 2)
            rho_eff = guidance_rho / (1.0 + 18.0 * att_energy)

            if k % ping_every == 0:
                field.ping_mbes(state, att, rng_mbes)
                _, var_map, rmse, imse, cov = field.evaluate_map()
                t_hist.append(t)
                imse_hist.append(imse)
                rmse_hist.append(rmse)
                cov_hist.append(cov)
                info_hist.append(field.cum_info)
                variance_maps.append(var_map)
                if T_eps is None and imse <= imse_threshold:
                    T_eps = t
                if guidance_rho > 0.0 or qp_rho > 0.0:
                    xp_n, yp_n, alp_n, kap_n, _ = path.eval(min(s_path + 16.0, path.s_max))
                    p_ahead = np.array([xp_n, yp_n])
                    if qp_rho > 0.0:
                        cached_surr = field.local_concave_surrogate(p_ahead)
                    y_target = (field.lateral_corridor_offset(p_ahead, alp_n, rho_eff, y_cor=20.0)
                                if guidance_rho > 0.0 and abs(kap_n) < 0.015 else 0.0)
                    y_perc_filt = 0.55 * y_perc_filt + 0.45 * y_target
                else:
                    y_perc_filt = 0.0

            d_hat, _, _ = obs.step(state, d_meas, tau_u_prev, tau_r_prev)
            tau_u, tau_r, xe, ye, s_path, _, _, _ = ctrl.step(
                state, path, s_path, SurveyUSV.U_ref, d_hat, az, att,
                info_surrogate=cached_surr, y_perc_offset=y_perc_filt
            )
            state, (tau_u_act, tau_r_act) = SurveyUSV.step(state, tau_u, tau_r, d_ext, dt)
            applied.record(tau_u_act, tau_r_act, tau_u_prev, tau_r_prev, state[5])
            tau_u_prev, tau_r_prev = tau_u_act, tau_r_act

            ye_list.append(ye)
            if s_path >= path.s_max - 2.0:
                break

        survey_runs[profile] = {
            "x": np.asarray(traj_x), "y": np.asarray(traj_y), "ye": np.asarray(ye_list),
            "t": t_hist, "imse": imse_hist, "rmse": rmse_hist, "coverage": cov_hist,
            "info": info_hist, "variance_maps": variance_maps, "threshold_s": T_eps,
            "duration_s": len(ye_list) * dt, "completed": bool(s_path >= path.s_max - 2.0),
            "terminal_virtual_progress_m": float(s_path),
            "applied": vars(applied), "qp": dict(ctrl.qp_diagnostics),
        }
        print(f"  {profile}: {len(t_hist)} pings, terminal IMSE={imse_hist[-1]:.3f}", flush=True)

    # Share the longest prefix present in every run, with the same scheduled
    # ping times and nine simulated beams per ping, including the initial ping.
    def matched_prefix(profiles_to_compare):
        ping_count = min(len(survey_runs[profile]["t"]) for profile in profiles_to_compare)
        last_index = ping_count - 1
        last_step = last_index * ping_every
        times = survey_runs[0.0]["t"][:ping_count]
        metrics = {}
        for profile in profiles_to_compare:
            run = survey_runs[profile]
            if run["t"][:ping_count] != times:
                raise RuntimeError("The survey cases do not share a common MBES sampling schedule.")
            y_error = np.abs(run["ye"][:last_step + 1])
            threshold_time = run["threshold_s"]
            metrics[str(profile)] = {
                "MAE_ye_m": float(np.mean(y_error)),
                "Max_ye_m": float(np.max(y_error)),
                "Depth_RMSE_m": run["rmse"][last_index],
                "IMSE_m2": run["imse"][last_index],
                "Coverage_pct": 100.0 * run["coverage"][last_index],
                "T_eps_s": threshold_time if threshold_time is not None and threshold_time <= times[-1] else None,
                "Cum_Info_nats": run["info"][last_index],
            }
        return {"ping_count": ping_count, "sounding_count": 9 * ping_count,
                "last_ping_s": times[-1], "ping_rate_hz": 1.0 / (dt * ping_every)}, metrics

    budget, matched = matched_prefix(rhos)
    layer_cases = (0.0, "guidance_only", "qp_only", 220.0)
    layer_budget, layer_matched = matched_prefix(layer_cases)
    common_ping_count = budget["ping_count"]
    common_time = budget["last_ping_s"]
    common_index = common_ping_count - 1
    common_step = common_index * ping_every
    terminal = {}
    for profile, run in survey_runs.items():
        terminal[str(profile)] = {
            "ping_count": len(run["t"]), "last_ping_s": run["t"][-1],
            "duration_s": run["duration_s"], "route_completed": run["completed"],
            "terminal_virtual_progress_m": run["terminal_virtual_progress_m"],
            "Depth_RMSE_m": run["rmse"][-1], "IMSE_m2": run["imse"][-1],
            "T_eps_s": run["threshold_s"], "applied": run["applied"], "qp": run["qp"],
        }
    print(f"  Common budget: {common_ping_count} pings and {common_time:.1f} s.", flush=True)

    # --- Plot Fig 6: Bathymetric Survey and Pareto Trade-Off ---
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.5))
    fig.subplots_adjust(wspace=0.36, hspace=0.36)
    X_g, Y_g = np.meshgrid(field.xs, field.ys)

    # (a) Ground-truth bathymetry + trajectories
    ax = axes[0, 0]
    im0 = ax.contourf(X_g, Y_g, field.h_true.reshape(field.shape), levels=18, cmap="viridis_r")
    cb0 = plt.colorbar(im0, ax=ax, pad=0.025, fraction=0.046)
    cb0.set_label("Depth (m)", fontsize=8)
    ax.plot(path.x_grid, path.y_grid, "w--", lw=1.0, alpha=0.9, label="Nominal lines")
    ax.plot(survey_runs[0.0]["x"][:common_step + 1], survey_runs[0.0]["y"][:common_step + 1],
            color="#E69F00", lw=1.35, label=r"Tracking ($\rho=0$)")
    ax.plot(survey_runs[220.0]["x"][:common_step + 1], survey_runs[220.0]["y"][:common_step + 1],
            color="#FF2A2A", lw=1.5, label=r"Perception ($\rho=220$)")
    ax.scatter([105, 140, 100], [44, 105, 164], marker="+", color="white", s=20,
               linewidths=0.9, label="Shoal centers")
    ax.set_title("(a) Reef bathymetry & trajectories", fontsize=9.5)
    ax.set_xlabel(r"$x$ (m)"); ax.set_ylabel(r"$y$ (m)")
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)

    # (b)-(c) Match both the ping budget and the color scale.
    vmax_std = np.sqrt(max(survey_runs[r]["variance_maps"][common_index].max() for r in (0.0, 220.0)))
    levels = np.linspace(0.0, vmax_std, 17)
    for ax, panel, rho in [(axes[0, 1], "b", 0.0), (axes[1, 0], "c", 220.0)]:
        run = survey_runs[rho]
        image = ax.contourf(X_g, Y_g, np.sqrt(run["variance_maps"][common_index]),
                            levels=levels, cmap="magma")
        colorbar = plt.colorbar(image, ax=ax, pad=0.025, fraction=0.046)
        colorbar.set_label(r"$\sigma_f$ (m)", fontsize=8)
        ax.plot(run["x"][:common_step + 1], run["y"][:common_step + 1],
                "c-", lw=1.1, alpha=0.85)
        ax.set_title(rf"({panel}) Map std at {common_ping_count} pings ($\rho={rho:g}$)", fontsize=9.5)
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"$y$ (m)")

    # (d) Show complete IMSE histories, with an inset using the matched budget.
    ax = axes[1, 1]
    ax.plot(survey_runs[0.0]["t"], survey_runs[0.0]["imse"], color="#D55E00", ls="--", lw=1.55,
            label=r"Tracking-only ($\rho=0$)")
    ax.plot(survey_runs[220.0]["t"], survey_runs[220.0]["imse"], color="#0072B2", ls="-", lw=1.65,
            label=r"Perception-coupled ($\rho=220$)")
    ax.axhline(imse_threshold, color="gray", ls=":", lw=1.1, label=rf"Target $\varepsilon_I={imse_threshold}$ m$^2$")
    ax.axvline(common_time, color="#303030", ls="-.", lw=1.1, label=f"Shared budget ({common_time:.1f} s)")
    ax.set_title("(d) IMSE histories and matched-budget trade-off", fontsize=9.5)
    ax.set_xlabel("Survey time (s)")
    ax.set_ylabel(r"Area-averaged IMSE (m$^2$)")
    ax.set_xlim(left=-5, right=max(run["t"][-1] for run in survey_runs.values()) + 8)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.94)

    ax_p = ax.inset_axes([0.145, 0.255, 0.355, 0.295])
    p_maes = [matched[str(r)]["MAE_ye_m"] for r in rhos]
    p_imses = [matched[str(r)]["IMSE_m2"] for r in rhos]
    ax_p.plot(p_maes, p_imses, "o", color="#007956", ms=3.6, zorder=4)
    for rho, mae, imse, offset in zip(rhos, p_maes, p_imses, [(-4, 5), (7, 5), (0, 6), (3, 6), (0, 6)]):
        ax_p.annotate(f"{rho:g}", (mae, imse), textcoords="offset points", xytext=offset, fontsize=7)
    ax_p.margins(x=0.21, y=0.28)
    ax_p.set_xlabel(r"$\mathrm{MAE}_{y_e}$ (m)", fontsize=6.5, labelpad=1.0)
    ax_p.set_ylabel(r"IMSE (m$^2$)", fontsize=6.5, labelpad=1.0)
    ax_p.set_title(r"Tested weights $\rho$", fontsize=6.8, pad=2.0)
    ax_p.tick_params(labelsize=6.8, pad=1.5)
    ax_p.grid(True, alpha=0.35)

    fig.savefig(os.path.join(FIG_DIR, "fig_sim_survey.pdf"), bbox_inches="tight")
    plt.close(fig)
    return {
        "common_budget": budget,
        "matched_budget": matched,
        "terminal": terminal,
        "layer_ablation": {"common_budget": layer_budget, "matched_budget": layer_matched},
    }


if __name__ == "__main__":
    t_all = time.perf_counter()
    exp1 = run_experiment_1()
    exp2 = run_experiment_2()
    exp2_sensitivity = [
        {"wave_seed": wave_seed, "imu_seed": imu_seed, "horizon_results": results}
        for wave_seed, imu_seed, results in [
            (101, 202, exp2),
            (102, 203, run_experiment_2(102, 203, make_plot=False)),
            (103, 204, run_experiment_2(103, 204, make_plot=False)),
        ]
    ]
    exp3, exp3_paired = run_experiment_3()
    all_results = {
        "runtime_environment": {
            "host": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "osqp": osqp.__version__,
            "thread_limits": {key: os.environ.get(key) for key in
                              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        },
        "exp1_tracking": exp1,
        "exp2_horizon": exp2,
        "exp2_seed_sensitivity": exp2_sensitivity,
        "exp3_ablation": exp3,
        "exp3_paired_seed_summary": exp3_paired,
        "exp4_survey_pareto": run_experiment_4(),
        "total_runtime_s": round(time.perf_counter() - t_all, 1),
    }
    result_text = json.dumps(all_results, indent=2, ensure_ascii=False, allow_nan=False)
    out_path = os.path.join(SIM_DIR, "sim_results.json")
    temp_path = out_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        f.write(result_text + "\n")
    os.replace(temp_path, out_path)
    print("\n=== SIMULATION SUMMARY ===")
    print(result_text)
