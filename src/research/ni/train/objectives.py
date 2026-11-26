"""Stage objectives (linear covariance, representation, decoder, dynamics, teacher)."""
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..config import window_spec
from ..models.predictors import BlockFlow
from ..models.representations import LinearVAMP, representation_loss


def fit_linear_representation(rep, x_cpu, c):
    """Train-only PCA or LinearVAMP covariance basis over configured train origins."""
    wspec = window_spec(c)
    rcfg = c['representation']
    features = x_cpu.shape[-1]
    present = x_cpu[:, wspec.origin:wspec.train_origin_end].reshape(-1, features).numpy()
    batch = int(rcfg['covariance_batch_size'])

    if rep.kind == 'pca':
        mean = present.mean(0, dtype=np.float64)
        cov = np.zeros((features, features), dtype=np.float64)
        for start in range(0, len(present), batch):
            centered = present[start:start + batch].astype(np.float64) - mean
            cov += centered.T @ centered / len(present)
        values, vectors = np.linalg.eigh(cov)
        matrix = vectors[:, np.argsort(values)[::-1][:rep.dimension]]
        details = dict(eigenvalues=values[::-1].tolist())
    else:
        lags = rcfg['lags']
        future = np.concatenate([
            x_cpu[:, wspec.origin + lag:wspec.train_origin_end + lag].reshape(-1, features).numpy()
            for lag in lags
        ])
        estimator = LinearVAMP(
            regularization=rcfg['ridge'],
            eigenvalue_cutoff=rcfg['linear_eigenvalue_cutoff'],
            covariance_batch_size=batch,
        )
        estimator.fit(np.tile(present, (len(lags), 1)), future)
        mean = estimator.mean0_
        matrix = estimator.whitening0_ @ estimator.left_singular_vectors_[:, :rep.dimension]
        details = dict(
            singular_values=estimator.singular_values_.tolist(),
            ridge0=estimator.ridge0_,
            ridge1=estimator.ridge1_,
        )

    rep.linear_mean.copy_(torch.as_tensor(mean, device=rep.linear_mean.device))
    rep.linear_matrix.copy_(torch.as_tensor(matrix, device=rep.linear_matrix.device))
    return details


def teacher_objective(model, teacher, indices, *, response, c):
    tcfg = c['training']
    sm = slice(model.structural_dim, model.target_dim)
    current = teacher['value'][indices, 0]
    target = teacher['value'][indices, 1:, sm]
    prediction = model.dense(current)
    value_loss = (prediction - target).square().mean()
    loss = value_loss
    scores = dict(teacher_value=value_loss.detach())
    if response:
        n_dir = int(tcfg['teacher_directions'])
        direction = int(torch.randint(n_dir, (), device=current.device))
        tangent = torch.zeros_like(current)
        tangent[:, sm] = teacher['response'][indices, 0, :, direction]
        with sdpa_kernel(SDPBackend.MATH):
            _, jvp = torch.autograd.functional.jvp(model.dense, current, tangent, create_graph=True)
        deriv_loss = ((jvp - teacher['response'][indices, 1:, :, direction]).square() / teacher['power']).mean()
        loss = loss + float(tcfg['teacher_response_weight']) * deriv_loss
        scores['teacher_response'] = deriv_loss.detach()
    return float(tcfg['teacher_weight']) * loss, scores


def stage_objective(
    model,
    stage,
    c,
    *,
    x,
    inputs,
    latent,
    history,
    indices,
    update,
    weights,
    rng,
    source_groups,
    sampling_mode,
    teacher=None,
):
    """Compute scalar loss and detached metrics for one microbatch of any stage."""
    wspec = window_spec(c)
    if stage == 'representation':
        rows, frames = indices // wspec.train_origins, indices % wspec.train_origins + wspec.origin
        lags = c['representation']['lags']
        lag = lags[(update - 1) % len(lags)]
        future_rows, future_frames = rows, frames + lag
        if model.representation.kind == 'shuffle':
            names, by_source = source_groups
            rows_np = rows.cpu().numpy() if torch.is_tensor(rows) else np.asarray(rows)
            f_rows = np.empty_like(rows_np)
            for name in np.unique(names[rows_np]):
                sel = names[rows_np] == name
                f_rows[sel] = rng.choice(by_source[name], int(sel.sum()))
            future_rows = torch.as_tensor(f_rows, device=x.device)
            future_frames = torch.as_tensor(
                rng.integers(wspec.origin, wspec.train_origin_end, size=len(rows_np)) + lag,
                device=x.device,
            )
        return representation_loss(
            model.representation,
            inputs[rows, frames],
            inputs[future_rows, future_frames],
            x[rows, frames],
            weights=weights,
            lag=lag,
            settings=c['representation'],
        )

    if stage == 'decoder':
        rows, frames = indices // wspec.train_origins, indices % wspec.train_origins + wspec.origin
        pred = model.decode(latent[rows, frames])
        loss = ((pred.float() - x[rows, frames]).square() * weights).sum(-1).mean()
        return loss, dict(reconstruction=loss.detach())

    # Dynamics stage
    if model.context_encoder is not None:
        h_batch = history[indices]
        target = x[indices, wspec.history:]
        cond = model.make_context(h_batch)
        future_pred, main_loss, scores = model.predictor.training_prediction(
            h_batch[..., :model.target_dim], target, context=cond,
        )
        decoded_weight = float(model.arm.get('decoded_weight', c['flow']['decoded_weight']))
        loss = main_loss
        if decoded_weight:
            aux = ((future_pred - target).square() * weights).sum(-1).mean()
            loss = loss + decoded_weight * aux
            scores = dict(flow=main_loss.detach(), decoded=aux.detach())
        else:
            scores = dict(flow=main_loss.detach())
        return loss, scores

    if isinstance(model.predictor, BlockFlow):
        hist = latent[indices, :wspec.history]
        target = latent[indices, wspec.history:]
        clean, loss, scores = model.predictor.training_prediction(hist, target)
        decoded_weight = float(model.arm.get('decoded_weight', c['flow']['decoded_weight']))
        if decoded_weight:
            decoded = model.decode(clean)
            aux = ((decoded.float() - x[indices, wspec.history:]).square() * weights).sum(-1).mean()
            loss = loss + decoded_weight * aux
            scores = dict(scores, decoded_auxiliary=aux.detach())
        return loss, {k: v.detach() for k, v in scores.items()}

    # MemoryMDN
    if sampling_mode == 'transition':
        rows, frames = indices // wspec.horizon, indices % wspec.horizon + wspec.origin
        offsets = torch.arange(-(wspec.history - 1), 1, device=x.device)
        hist = latent[rows[:, None], frames[:, None] + offsets]
        loss = -model.predictor.log_prob(hist, latent[rows, frames + 1]).mean() / model.dimension
    else:
        frames = torch.arange(wspec.origin, wspec.origin + wspec.horizon, device=x.device)
        offsets = torch.arange(-(wspec.history - 1), 1, device=x.device)
        hist = latent[indices[:, None, None], frames[None, :, None] + offsets]
        loss = -model.predictor.log_prob(hist, latent[indices, wspec.history:]).mean() / model.dimension
    return loss, dict(nll_per_dimension=loss.detach())
