"""Authoritative configuration resolution, derived specs, and artifact I/O for Ni workflows."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from src.runtime.config import save_csv, save_json as write_json, save_torch as atomic_save
from src.runtime.paths import REPO, resolve_path


DEFAULTS = dict(
    seed=20261025,
    model_seeds=[20261025, 20261026, 20261027],
    window=dict(
        dt_ps=0.1,
        history=4,
        horizon=60,
        extended_history=13,
        train_origin_end=54,
        expansion_start_ps=20.0,
        expansion_cap_per_ancestor=80,
    ),
    measurements=dict(
        groups=[
            dict(name='bond_order', size=40, smooth=False),
            dict(name='tda', size=113, smooth=False),
            dict(name='density', size=74, smooth=True),
            dict(name='velocity', size=17, smooth=True),
        ],
        regional_dim=87,
        order_columns=[
            'bond_order/l6_qbar',
            'bond_order/l6_coherence_mean',
            'bond_order/l4_qbar',
            'bond_order/l6_wbar',
        ],
        regimes=['original', 'liquid_liquid', 'growing_front'],
        bounds_version='v2',
    ),
    context=dict(
        radii_A=[8.0, 12.0, 20.0],
        ordering_radius_A=12.0,
        radial_channels=4,
        max_ell=6,
        shell_fractions=[0.35, 0.6, 0.85],
        shell_width_fraction=0.1,
        nearest=80,
        batch_size=64,
        checkpoint_every_frames=32,
        smooth_batch_size=512,
        workers=12,
    ),
    annotation=dict(
        ptm_crystal_types=[1, 2, 3],
        ptm_rmsd_cutoff=0.1,
        nearest=80,
        normalized_radius_A=8.0,
        checkpoint_every_frames=64,
        checkpoint_margin_seconds=120,
    ),
    normalization=dict(
        raw_scale_floor=1e-4,
        transformed_scale_floor=1e-4,
        active_std_floor=1e-8,
        predictor_scale_floor=1e-5,
        probe_scale_floor=1e-6,
        raw_order_scale_floor=1e-12,
        increment_scale_floor=0.05,
        response_power_floor=1e-6,
    ),
    model=dict(
        width=256,
        latent=32,
        mixtures=8,
        mlp_depth=2,
        mdn_scale_floor=0.02,
        vae_logvar_clamp=[-12.0, 8.0],
        filter_decays=[0.5, 0.8, 0.95],
        history_encoder_layers=2,
    ),
    flow=dict(
        history=4,
        horizon=60,
        width=128,
        layers=4,
        heads=4,
        flow_steps=32,
        decoded_weight=0.25,
        ema_decay=0.999,
        history_noise=0.0,
        t_min=0.001,
        t_max=0.999,
        rope_base=10000.0,
        fourier_freqs=128,
        fourier_scale=1000.0,
        eps=1e-6,
        singleton_spatial_attention=True,
    ),
    representation=dict(
        lags=[5, 10],
        ridge=0.001,
        beta=0.001,
        hybrid_recon_weight=1.0,
        flow_width=256,
        flow_depth=3,
        flow_path_sigma=0.001,
        linear_eigenvalue_cutoff=1e-10,
        covariance_batch_size=16384,
    ),
    support=dict(
        epsilon=1e-6,
        tolerance=1e-5,
        scale_floor=1e-4,
        chunk_size=8192,
        eigval_chunk_size=1024,
    ),
    training=dict(
        updates=32000,
        warmup=1600,
        dynamics_updates=3200,
        dynamics_warmup=160,
        repr_epochs=12,
        decoder_epochs=12,
        dynamics_epochs=12,
        warmup_epochs=1,
        batch_size=256,
        microbatch=256,
        lr=1e-3,
        min_lr_ratio=0.01,
        weight_decay=1e-5,
        gradient_clip=10.0,
        mixed_precision=True,
        save_every=250,
        log_every=100,
        encode_batch_size=8192,
        checkpoint_margin_seconds=180,
        snapshot_updates=[],
        teacher_batch=32,
        teacher_every=4,
        teacher_weight=0.1,
        teacher_response_weight=0.25,
        teacher_steps=20,
        teacher_directions=2,
        teacher_dt_fs=5,
        decoder_seed_offset=207,
        stage_seed_stride=100000,
    ),
    evaluation=dict(
        particles=32,
        batch_size=16,
        rare_particles=256,
        rare_batch_size=2,
        rare_per_source_regime=2,
        per_source_regime=4,
        bootstrap=1000,
        horizons_frames=[10, 30, 60],
        increment_lags=[1, 5],
        order_lags=[1, 3, 5, 10, 30],
        response_frames=[0, 3, 9, 19],
        response_batch_size=16,
        phase_threshold=0.5,
        entry_width=3,
        liquid_fraction_max=0.05,
        high_order_quantile=0.8,
        coverage_quantiles=[0.05, 0.95],
        ci_quantiles=[0.025, 0.975],
        probe_samples=60000,
        probe_C=1.0,
        probe_max_iter=1000,
        probe_threads=2,
        phase_nll_clip=1e-7,
        r2_variance_floor=1e-20,
        rank_floor=1e-30,
        bounds_tolerance=1e-5,
        encode_batch_size=2048,
        phase_probe_space='latent',
        checkpoint_margin_seconds=180,
    ),
    diagnostics=dict(
        per_source_regime=2,
        particles=32,
        batch_size=16,
        bootstrap=1000,
        default_gridpoints=32,
        gridpoints=[32],
        snapshot_updates=[],
        increment_chunk_size=128,
        seed_offset=970003,
        checkpoint_margin_seconds=60,
    ),
    kinetics=dict(
        lags=[1, 5, 10, 30, 60],
        operator_lags=[1, 5, 10, 30],
        native_lags=[5, 10],
        ranks=[2, 4, 8, 16, 32],
        history_controls=[1, 4],
        ridge=0.001,
        covariance_cutoff=1e-8,
        variance_floor=1e-4,
        field_draws=4,
        particles=32,
        flow_steps=64,
        flow_path_sigma=0.001,
        batch_size=64,
        encode_batch_size=4096,
        fit_batch_size=8192,
        bootstrap=1000,
        per_source_regime=4,
        lag_seed_stride=10000,
        checkpoint_margin_seconds=30,
    ),
    preordering=dict(
        particles=32,
        batch_size=16,
        bootstrap=1000,
        quantiles=[0.7, 0.8, 0.9],
        primary_quantile=0.8,
        horizons_frames=[10, 30, 60],
        lags_frames=[1, 2, 5, 10, 20, 30, 50],
        secondary_dwell_lengths=[2, 5, 10, 20],
        masks=['probe', 'historical', 'unmasked'],
        methods=['model', 'shuffled'],
        baselines=['climatology', 'persistence', 'conditional_flag',
                   'origin_values', 'history_regression'],
        ridge_alpha=1.0,
        panel=dict(per_ancestor_regime=24, liquid_fraction_max=0.05),
        decision=dict(mask='probe', memory_margin=0.05),
        checkpoint_every_batches=50,
        checkpoint_margin_seconds=180,
    ),
    plotting=dict(
        examples=8,
        scatter_max=8000,
        dpi=150,
        alpha=0.25,
    ),
    runtime=dict(
        hours=12,
        local_devices=[],
        remote_workers=0,
        workers=2,
        partitions='RTX6000PRO,A100,A40,L40S',
        gres='gpu:1',
        cpus=6,
        mem='48G',
        max_attempts=2,
        poll_seconds=15,
        stop_margin_seconds=600,
        allocation_reserve_seconds=180,
        min_continuation_seconds=900,
        kill_grace_seconds=10,
        open_files_limit=4096,
        torch_threads=1,
        bundle_directories=['src', 'configs', 'docs/metrics'],
        bundle_files=['machine.local.yaml'],
    ),
)


def _merge(base, override):
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _expand_arms(c):
    if 'arms' in c or 'treatments' not in c:
        return c
    arms = []
    for seed in c['model_seeds']:
        for item in c['treatments']:
            spec = dict(item, seed=seed)
            tname = spec.get('treatment', spec.get('kind', 'arm'))
            spec.setdefault('name', f'{tname}-s{seed}')
            arms.append(spec)
    c['arms'] = arms
    return c


def resolve(c):
    """Merge config over DEFAULTS and expand compact treatment×seed recipes."""
    merged = _merge(DEFAULTS, c)
    return _expand_arms(merged)


@dataclass(frozen=True)
class WindowSpec:
    dt_ps: float
    history: int
    horizon: int
    extended_history: int
    train_origin_end: int

    @property
    def origin(self):
        return self.history - 1

    @property
    def total(self):
        return self.history + self.horizon

    @property
    def train_origins(self):
        return self.train_origin_end - self.origin

    def frames_to_ps(self, frames):
        return round(frames * self.dt_ps, 4)


@dataclass(frozen=True)
class MeasurementSpec:
    groups: tuple
    regional_dim: int
    order_columns: tuple
    regimes: tuple

    @property
    def target_dim(self):
        return sum(g['size'] for g in self.groups)

    @property
    def group_slices(self):
        out, pos = [], 0
        for g in self.groups:
            out.append((g['name'], pos, pos + g['size']))
            pos += g['size']
        return tuple(out)

    @property
    def structural_dim(self):
        return sum(g['size'] for g in self.groups if not g.get('smooth', False))

    @property
    def smooth_dim(self):
        return sum(g['size'] for g in self.groups if g.get('smooth', False))

    @property
    def smooth_slice(self):
        return slice(self.structural_dim, self.target_dim)

    @property
    def combined_dim(self):
        return self.target_dim + self.regional_dim


def window_spec(c):
    w = c['window']
    return WindowSpec(
        dt_ps=float(w['dt_ps']),
        history=int(w['history']),
        horizon=int(w['horizon']),
        extended_history=int(w['extended_history']),
        train_origin_end=int(w['train_origin_end']),
    )


def measurement_spec(c):
    m = c['measurements']
    return MeasurementSpec(
        groups=tuple(m['groups']),
        regional_dim=int(m['regional_dim']),
        order_columns=tuple(m['order_columns']),
        regimes=tuple(m['regimes']),
    )


def read(path):
    return json.loads(resolve_path(path).read_text())


def root(c):
    return resolve_path(c['output'])


def cache(c):
    return resolve_path(c['cache'])


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def derived_seed(*parts):
    return int(digest(list(parts))[:12], 16)


def write_table(rows, out_dir, name, *, columns=None):
    save_csv(Path(out_dir) / 'tables' / f'{name}.csv', rows, columns=columns)


__all__ = [
    'DEFAULTS', 'REPO', 'WindowSpec', 'MeasurementSpec',
    'resolve', 'window_spec', 'measurement_spec',
    'read', 'write_json', 'write_table', 'atomic_save', 'digest', 'derived_seed',
    'root', 'cache', 'resolve_path',
]
