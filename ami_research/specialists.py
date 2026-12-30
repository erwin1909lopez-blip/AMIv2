"""Los 9 bots especialistas estrictamente no neuronales de AMI."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.linear_model import Ridge

from .contracts import SpecialistReport, normalize_probs


def _gaussian_to_3class(
    mu: np.ndarray,
    sigma: np.ndarray,
    deadband: float,
    df_t: float | None = None,
) -> np.ndarray:
    """Convert continuous return distribution (mu, sigma) into [P(down), P(flat), P(up)]."""
    s = np.maximum(sigma, 1e-5)
    z_up = (deadband - mu) / s
    z_dn = (-deadband - mu) / s
    if df_t is None:
        p_down = norm.cdf(z_dn)
        p_up = 1.0 - norm.cdf(z_up)
    else:
        p_down = student_t.cdf(z_dn, df=df_t)
        p_up = 1.0 - student_t.cdf(z_up, df=df_t)
    p_flat = np.maximum(0.0, 1.0 - p_down - p_up)
    return normalize_probs(np.column_stack([p_down, p_flat, p_up]))


class BaseSpecialist(ABC):
    bot_id: str = "BASE-000"
    family: str = "base"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseSpecialist":
        ...

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        ...


class StudentTSpecialist(BaseSpecialist):
    """STA-005_student_t: Heavy-tailed Student-t predictive model with robust scale."""

    bot_id = "STA-005_student_t"
    family = "statistical_heavy_tail"

    def __init__(self, df_t: float = 4.5, deadband: float = 0.0005) -> None:
        self.df_t = df_t
        self.deadband = deadband
        self.coef_: np.ndarray = np.zeros(4)
        self.scale_: float = 0.002

    def fit(self, train_df: pd.DataFrame) -> "StudentTSpecialist":
        X = train_df[["ret_1", "ret_3", "zscore_20", "vol_12"]].to_numpy(dtype=np.float64)
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        X_aug = np.column_stack([np.ones(len(X)), X])
        reg = Ridge(alpha=15.0, fit_intercept=False).fit(X_aug, y)
        self.coef_ = reg.coef_
        resid = y - reg.predict(X_aug)
        mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
        self.scale_ = float(max(mad, 0.0008))
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        X = df[["ret_1", "ret_3", "zscore_20", "vol_12"]].to_numpy(dtype=np.float64)
        X_aug = np.column_stack([np.ones(len(X)), X])
        mu = X_aug @ self.coef_
        sigma = np.maximum(0.6 * self.scale_ + 0.5 * df["vol_12"].to_numpy(dtype=np.float64), 0.0008)
        probs = _gaussian_to_3class(mu, sigma, self.deadband, df_t=self.df_t)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


class MarkovRegimeSpecialist(BaseSpecialist):
    """MAT-016_markov_regime: Empirical Markov regime-conditioned transition & class prior."""

    bot_id = "MAT-016_markov_regime"
    family = "markov_regime"

    def __init__(self, smoothing: float = 4.0) -> None:
        self.smoothing = smoothing
        self.regime_probs_: Dict[int, np.ndarray] = {}
        self.regime_mu_: Dict[int, float] = {}
        self.global_probs_: np.ndarray = np.full(3, 1.0 / 3.0)

    def fit(self, train_df: pd.DataFrame) -> "MarkovRegimeSpecialist":
        y_cls = train_df["target_cls"].to_numpy(dtype=np.int64)
        y_ret = train_df["target_ret"].to_numpy(dtype=np.float64)
        reg = train_df["regime"].to_numpy(dtype=np.int64)
        counts = np.bincount(y_cls, minlength=3).astype(np.float64) + self.smoothing
        self.global_probs_ = counts / counts.sum()

        for r in [0, 1, 2]:
            mask = reg == r
            if mask.sum() >= 10:
                c = np.bincount(y_cls[mask], minlength=3).astype(np.float64) + self.smoothing
                self.regime_probs_[r] = c / c.sum()
                self.regime_mu_[r] = float(np.mean(y_ret[mask]))
            else:
                self.regime_probs_[r] = self.global_probs_.copy()
                self.regime_mu_[r] = 0.0
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        reg = df["regime"].to_numpy(dtype=np.int64)
        ret_1 = df["ret_1"].to_numpy(dtype=np.float64)
        probs = np.zeros((len(df), 3), dtype=np.float64)
        mu = np.zeros(len(df), dtype=np.float64)
        for i, r in enumerate(reg):
            base = self.regime_probs_.get(int(r), self.global_probs_).copy()
            # Slight regime-dependent tilt from lagged return
            tilt = 0.04 * np.tanh(ret_1[i] / 0.003) * (1.0 if r == 1 else -0.6)
            base[2] = max(0.01, base[2] + tilt)
            base[0] = max(0.01, base[0] - tilt)
            probs[i] = base / base.sum()
            mu[i] = self.regime_mu_.get(int(r), 0.0)
        unc = df["vol_12"].to_numpy(dtype=np.float64)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=unc,
            regime=reg,
        )


class KalmanTrendSpecialist(BaseSpecialist):
    """STA-003_kalman_trend: Local linear trend (level + velocity) Kalman filter."""

    bot_id = "STA-003_kalman_trend"
    family = "state_space_kalman"

    def __init__(self, q_level: float = 1e-5, q_vel: float = 5e-7, r_obs: float = 8e-5) -> None:
        self.q_level = q_level
        self.q_vel = q_vel
        self.r_obs = r_obs
        self.deadband = 0.0005
        self.vel_scale_ = 0.12

    def _run_filter(self, log_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(log_p)
        x = np.array([log_p[0], 0.0])  # [level, velocity]
        P = np.eye(2) * 1e-3
        F = np.array([[1.0, 1.0], [0.0, 0.85]])
        Q = np.diag([self.q_level, self.q_vel])
        H = np.array([[1.0, 0.0]])
        R = np.array([[self.r_obs]])

        vel = np.zeros(n, dtype=np.float64)
        unc = np.zeros(n, dtype=np.float64)
        for i in range(n):
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q
            vel[i] = float(x_pred[1])
            unc[i] = float(np.sqrt(max(P_pred[0, 0] + self.r_obs, 1e-7)))
            y_obs = log_p[i] - (H @ x_pred)[0]
            S = (H @ P_pred @ H.T + R)[0, 0]
            K = (P_pred @ H.T)[:, 0] / S
            x = x_pred + K * y_obs
            P = (np.eye(2) - np.outer(K, H[0])) @ P_pred
        return vel, unc

    def fit(self, train_df: pd.DataFrame) -> "KalmanTrendSpecialist":
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        log_p = np.log(train_df["close"].to_numpy(dtype=np.float64))
        vel, _ = self._run_filter(log_p)
        denom = float(np.sum(vel**2)) + 1e-6
        self.vel_scale_ = float(np.clip(np.sum(vel * y) / denom, -0.35, 0.35))
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        log_p = np.log(df["close"].to_numpy(dtype=np.float64))
        vel, unc = self._run_filter(log_p)
        mu = vel * self.vel_scale_
        sigma = np.maximum(0.4 * unc + 0.7 * df["vol_12"].to_numpy(dtype=np.float64), 0.0010)
        probs = _gaussian_to_3class(mu, sigma, self.deadband, df_t=5.0)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


class BayesianNIGSpecialist(BaseSpecialist):
    """STA-014_bayesian_nig: Online Normal-Inverse-Gamma conjugate Bayesian updater."""

    bot_id = "STA-014_bayesian_nig"
    family = "bayesian_conjugate"

    def __init__(self, decay: float = 0.992) -> None:
        self.decay = decay
        self.mu0 = 0.0
        self.kappa0 = 25.0
        self.alpha0 = 4.0
        self.beta0 = 1e-5
        self.deadband = 0.0005

    def fit(self, train_df: pd.DataFrame) -> "BayesianNIGSpecialist":
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        self.mu0 = float(np.mean(y)) * 0.15
        self.beta0 = float(np.var(y) * self.alpha0)
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        r = df["ret_1"].to_numpy(dtype=np.float64)
        n = len(r)
        mu_n = self.mu0
        kappa_n = self.kappa0
        alpha_n = self.alpha0
        beta_n = self.beta0

        mu_out = np.zeros(n, dtype=np.float64)
        sigma_out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            pred_var = beta_n * (kappa_n + 1.0) / (alpha_n * kappa_n)
            mu_out[i] = mu_n * 0.5
            sigma_out[i] = float(np.sqrt(max(pred_var, 1e-7)))
            # Causal Bayesian update with forgetting factor
            kappa_eff = kappa_n * self.decay
            alpha_eff = max(1.5, alpha_n * self.decay)
            beta_eff = max(1e-7, beta_n * self.decay)
            obs = r[i]
            new_kappa = kappa_eff + 1.0
            new_mu = (kappa_eff * mu_n + obs) / new_kappa
            new_alpha = alpha_eff + 0.5
            new_beta = beta_eff + 0.5 * (kappa_eff / new_kappa) * ((obs - mu_n) ** 2)
            mu_n, kappa_n, alpha_n, beta_n = new_mu, new_kappa, new_alpha, new_beta

        probs = _gaussian_to_3class(mu_out, sigma_out, self.deadband, df_t=5.0)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu_out,
            uncertainty=sigma_out,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


class SpectralFFTSpecialist(BaseSpecialist):
    """MAT-025_spectral_fft: Causal rolling FFT dominant-frequency extrapolation."""

    bot_id = "MAT-025_spectral_fft"
    family = "spectral_fft"

    def __init__(self, window: int = 32, top_k: int = 3) -> None:
        self.window = window
        self.top_k = top_k
        self.deadband = 0.0005
        self.gain_ = 0.35

    def fit(self, train_df: pd.DataFrame) -> "SpectralFFTSpecialist":
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        r = df["ret_1"].to_numpy(dtype=np.float64)
        n = len(r)
        mu = np.zeros(n, dtype=np.float64)
        w = self.window
        for i in range(n):
            if i < w:
                mu[i] = 0.0
                continue
            seg = r[i - w : i] - np.mean(r[i - w : i])
            fft_vals = np.fft.rfft(seg)
            mags = np.abs(fft_vals)
            idx = np.argsort(mags)[::-1][: self.top_k]
            # Extrapolate 1 step ahead using top-k harmonics
            t_next = float(w)
            pred = 0.0
            for k in idx:
                if k == 0:
                    continue
                amp = np.abs(fft_vals[k]) * (2.0 / w)
                phase = np.angle(fft_vals[k])
                pred += amp * np.cos(2.0 * np.pi * k * t_next / w + phase)
            mu[i] = pred * self.gain_

        sigma = np.maximum(df["vol_12"].to_numpy(dtype=np.float64) * 0.75, 0.0007)
        probs = _gaussian_to_3class(mu, sigma, self.deadband)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


class OUMeanReversionSpecialist(BaseSpecialist):
    """QNT-014_ou_mean_rev: Ornstein-Uhlenbeck mean reversion on causal z-scores."""

    bot_id = "QNT-014_ou_mean_rev"
    family = "mean_reversion_ou"

    def __init__(self) -> None:
        self.theta_ = 0.15
        self.deadband = 0.0005

    def fit(self, train_df: pd.DataFrame) -> "OUMeanReversionSpecialist":
        z = train_df["zscore_20"].to_numpy(dtype=np.float64)
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        denom = float(np.sum(z**2)) + 1e-6
        slope = float(np.sum(z * y) / denom)
        self.theta_ = float(np.clip(-slope, 0.0002, 0.003))
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        z20 = df["zscore_20"].to_numpy(dtype=np.float64)
        z60 = df["zscore_60"].to_numpy(dtype=np.float64)
        mu = -self.theta_ * (0.7 * z20 + 0.3 * z60)
        sigma = np.maximum(df["vol_12"].to_numpy(dtype=np.float64) * 0.80, 0.0007)
        probs = _gaussian_to_3class(mu, sigma, self.deadband)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


class ARRidgeSpecialist(BaseSpecialist):
    """QNT-007_ar_ridge: Autoregressive Ridge regression over multi-horizon returns."""

    bot_id = "QNT-007_ar_ridge"
    family = "autoregressive_ridge"

    def __init__(self, alpha: float = 45.0) -> None:
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)
        self.cols = ["ret_1", "ret_3", "ret_6", "ret_12", "ema_diff_12_48", "vol_ratio"]
        self.resid_std_ = 0.002
        self.deadband = 0.0005

    def fit(self, train_df: pd.DataFrame) -> "ARRidgeSpecialist":
        X = train_df[self.cols].to_numpy(dtype=np.float64)
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        self.model = Ridge(alpha=self.alpha).fit(X, y)
        resid = y - self.model.predict(X)
        self.resid_std_ = float(max(np.std(resid), 0.0008))
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        X = df[self.cols].to_numpy(dtype=np.float64)
        mu = self.model.predict(X)
        sigma = np.maximum((0.55 * self.resid_std_ + 0.55 * df["vol_12"].to_numpy(dtype=np.float64)), 0.0009)
        probs = _gaussian_to_3class(mu, sigma, self.deadband, df_t=5.5)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


class VolMomentumSpecialist(BaseSpecialist):
    """MOM-001_vol_momentum: Volatility-adjusted momentum with volume confirmation."""

    bot_id = "MOM-001_vol_momentum"
    family = "momentum"

    def __init__(self) -> None:
        self.scale_ = 0.001
        self.deadband = 0.0005

    def fit(self, train_df: pd.DataFrame) -> "VolMomentumSpecialist":
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        self.scale_ = float(max(np.std(y) * 0.65, 0.0006))
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        r3 = df["ret_3"].to_numpy(dtype=np.float64)
        r12 = df["ret_12"].to_numpy(dtype=np.float64)
        vol = np.maximum(df["vol_12"].to_numpy(dtype=np.float64), 1e-4)
        vz = np.clip(df["vol_z_20"].to_numpy(dtype=np.float64), -2.0, 2.0)
        raw_mom = (0.6 * (r3 / (vol * np.sqrt(3.0))) + 0.4 * (r12 / (vol * np.sqrt(12.0)))) * (
            1.0 + 0.1 * vz
        )
        mu = np.tanh(raw_mom * 0.45) * self.scale_
        sigma = np.maximum(vol * 0.72, 0.0007)
        probs = _gaussian_to_3class(mu, sigma, self.deadband)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


class SymbolicGPSpecialist(BaseSpecialist):
    """EVO-012_symbolic_gp: Non-linear symbolic expression discovered by GP."""

    bot_id = "EVO-012_symbolic_gp"
    family = "symbolic_evolution"

    def __init__(self) -> None:
        self.gain_ = 0.001
        self.deadband = 0.0005

    def fit(self, train_df: pd.DataFrame) -> "SymbolicGPSpecialist":
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        sig = self._eval_expr(train_df)
        denom = float(np.sum(sig**2)) + 1e-8
        self.gain_ = float(np.clip(np.sum(sig * y) / denom, -0.005, 0.005))
        self.deadband = float(np.quantile(np.abs(y), 0.33))
        return self

    @staticmethod
    def _eval_expr(df: pd.DataFrame) -> np.ndarray:
        r1 = df["ret_1"].to_numpy(dtype=np.float64)
        z20 = df["zscore_20"].to_numpy(dtype=np.float64)
        vr = df["vol_ratio"].to_numpy(dtype=np.float64)
        ema_d = df["ema_diff_12_48"].to_numpy(dtype=np.float64)
        return np.tanh(ema_d * 120.0) * np.sqrt(np.clip(vr, 0.2, 3.0)) - 0.35 * np.tanh(z20) + 25.0 * r1

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        mu = self._eval_expr(df) * self.gain_
        sigma = np.maximum(df["vol_12"].to_numpy(dtype=np.float64) * 0.70, 0.0007)
        probs = _gaussian_to_3class(mu, sigma, self.deadband)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
        )


def build_default_specialists() -> List[BaseSpecialist]:
    """Instantiate all 9 diverse non-neuronal AMI specialists."""
    return [
        StudentTSpecialist(),
        MarkovRegimeSpecialist(),
        KalmanTrendSpecialist(),
        BayesianNIGSpecialist(),
        SpectralFFTSpecialist(),
        OUMeanReversionSpecialist(),
        ARRidgeSpecialist(),
        VolMomentumSpecialist(),
        SymbolicGPSpecialist(),
    ]
