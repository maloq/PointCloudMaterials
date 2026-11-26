"""Unified fixed-budget resumable training engine with microbatch accumulation & EMA."""
import math
import os
import time

import numpy as np
import torch

from src.runtime.tracking import NullTracker, make_tracker
from ..config import atomic_save, digest, root, window_spec, write_json, write_table
from ..data.bank import load_teacher_bank
from ..models.forecast import build_model
from ..models.predictors import BlockFlow
from ..models.representations import fit_flow_prior
from .objectives import fit_linear_representation, stage_objective, teacher_objective


def _default_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def encode_batched(model, values, *, batch_size=8192):
    shape = values.shape
    device = next(model.parameters()).device
    flat = values.reshape(-1, shape[-1])
    out = [model.encode(flat[s:s + batch_size].to(device)).cpu() for s in range(0, len(flat), batch_size)]
    return torch.cat(out).reshape(*shape[:-1], -1)


def _remap_state_dict(state_dict, model, *, is_ordering=False):
    """Map legacy checkpoint key layouts cleanly onto ForecastModel when needed."""
    keys = set(state_dict)
    model_keys = set(model.state_dict())
    if keys == model_keys:
        return state_dict
    if is_ordering and any(k.startswith('encoder.') for k in keys):
        mapped = {}
        for k, v in state_dict.items():
            if k.startswith('encoder.'):
                mapped['context_encoder.' + k[len('encoder.'):]] = v
            elif k.startswith('dense_head.'):
                mapped[k] = v
            else:
                mapped['predictor.' + k] = v
        return mapped
    if any(k.startswith('transition.') for k in keys) and not any(k.startswith('representation.') for k in keys):
        mapped = {}
        for k, v in state_dict.items():
            if k.startswith('transition.'):
                mapped['predictor.' + k[len('transition.'):]] = v
            else:
                mapped['representation.' + k] = v
        return mapped
    return {k: v for k, v in state_dict.items() if k in model_keys}


def load_fitted(c, arm, *, load_fn, device=None):
    """Load a completed ForecastModel (applying EMA weights when saved)."""
    dev = _default_device(device)
    folder = root(c) / 'analyses' / arm['name'] / 'technical'
    saved = torch.load(folder / 'final.pt', map_location=dev, weights_only=False)
    bank = load_fn(c, arm)[1] if arm.get('measurement_support', False) else None
    model = build_model(c, arm, bank=bank).to(dev)
    is_ordering = model.context_encoder is not None
    if 'ema' in saved and saved['ema'] is not None:
        model.load_state_dict(_remap_state_dict(saved['ema'], model, is_ordering=is_ordering))
    else:
        model.load_state_dict(_remap_state_dict(saved['model'], model, is_ordering=is_ordering))
        if saved.get('predictor_ema') is not None:
            model.predictor.load_state_dict(saved['predictor_ema'])
    return model.eval(), saved


def _source_groups(bank, train_rows):
    names = np.asarray([bank['rows'][i]['source'] for i in train_rows])
    return names, {name: np.flatnonzero(names == name) for name in np.unique(names)}


def _load_source_encoder(model, plan, arm, device):
    source = plan['checkpoints'][arm['name']]
    state = torch.load(source['path'], map_location=device, weights_only=False)
    raw = state['model']
    rep_keys = set(model.representation.state_dict())
    filtered = {k: v for k, v in raw.items() if k in rep_keys}
    model.representation.load_state_dict(filtered)


def _stages_for(arm, is_ordering):
    if is_ordering:
        return ['dynamics']
    if 'stages' in arm:
        return list(arm['stages'])
    rep_kind = arm.get('representation', arm.get('kind', 'direct'))
    if rep_kind == 'direct' or arm.get('source_arm') is not None:
        return ['dynamics']
    return ['representation', 'decoder', 'dynamics']


def _cosine_lr(base_lr, step, warmup, total, min_ratio):
    warm = min(step / max(1, warmup), 1.0)
    progress = max(0, step - warmup) / max(1, total - warmup)
    cosine = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * warm * cosine


def _update_ema(module, ema, decay):
    with torch.no_grad():
        params = dict(module.named_parameters())
        for key, value in module.state_dict().items():
            if key in params:
                ema[key].lerp_(value.detach(), 1.0 - decay)
            else:
                ema[key].copy_(value)


def fit_arm(
    c,
    arm,
    deadline,
    *,
    load_fn,
    family,
    sampling_mode='sequence',
    run_prefix='ni',
    debug=False,
    max_updates=None,
    device=None,
):
    """Fixed-budget multi-stage trainer supporting transition, sequence, and replacement sampling."""
    dev = _default_device(device)
    wspec = window_spec(c)
    settings = c['training']
    folder = root(c) / 'analyses' / arm['name'] / 'technical'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        return True

    plan, bank = load_fn(c, arm)
    train = np.asarray(bank['train_rows'])
    if arm.get('training_sources') is not None:
        sources = sorted(
            {bank['rows'][i]['ancestor'] for i in train},
            key=lambda s: digest([c['seed'], s]),
        )[:arm['training_sources']]
        train = np.asarray([i for i in train if bank['rows'][i]['ancestor'] in sources])
    write_json(folder / 'training-rows.json', dict(
        indices=train.tolist(),
        ancestors=sorted({bank['rows'][i]['ancestor'] for i in train}),
    ))

    x_cpu = bank['x'][train].contiguous()
    is_ordering = 'history_frames' in arm
    history_dev = bank['history'][train].to(dev) if is_ordering else None
    input_cpu = x_cpu if (is_ordering or 'input' not in bank) else bank['input'][train].contiguous()
    weights = bank['weights'].to(dev)
    source_groups = _source_groups(bank, train)

    teacher = None
    if is_ordering and arm.get('teacher', 'none') != 'none':
        pkt = load_teacher_bank(c, bank)
        mask = pkt['train']
        teacher = {k: pkt[k][mask].to(dev) for k in ('value', 'response')}
        teacher['power'] = pkt['power'].to(dev)

    identity = digest([plan['identity'], arm])
    torch.manual_seed(int(arm['seed']))
    rng = np.random.default_rng(int(arm['seed']))
    model = build_model(c, arm, bank=bank).to(dev)
    x_dev = x_cpu.to(dev)
    inputs_dev = x_dev if input_cpu.data_ptr() == x_cpu.data_ptr() else input_cpu.to(dev)
    stages = _stages_for(arm, is_ordering)

    previous = None
    completed, records = [], []
    global_update = 0
    ema = None
    ema_module = model if is_ordering else (model.predictor if isinstance(model.predictor, BlockFlow) else None)

    if (folder / 'last.pt').exists():
        previous = torch.load(folder / 'last.pt', map_location=dev, weights_only=False)
        model.load_state_dict(previous['model'])
        completed = list(previous['completed'])
        records = list(previous['history'])
        global_update = int(previous['global_update'])
        ema = previous.get('ema') if is_ordering else previous.get('predictor_ema')
        rng.bit_generator.state = previous['rng']
        torch.set_rng_state(previous['torch_rng'].cpu())
        if dev.type == 'cuda' and previous.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(previous['cuda_rng'].cpu())
    else:
        if model.support is not None:
            model.support.fit(x_dev, chunk_size=int(c['support']['chunk_size']))
        if arm.get('source_arm') is not None:
            _load_source_encoder(model, plan, arm, dev)
        elif model.representation is not None and model.representation.kind.startswith('fmrc'):
            fit_flow_prior(model.representation, x_dev.flatten(0, 1))
        if is_ordering:
            with torch.no_grad():
                model.predictor.location.copy_(x_dev.mean((0, 1)))
                model.predictor.scale.copy_(
                    x_dev.std((0, 1), unbiased=False).clamp_min(float(c['normalization']['predictor_scale_floor'])),
                )
            ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    del bank

    optimizer = None
    stage, stage_update = stages[0], 0
    latent = None

    def save(final=False, filename=None):
        payload = dict(
            identity=identity,
            data_identity=plan['data_identity'],
            arm=arm,
            model=model.state_dict(),
            ema=ema if is_ordering else None,
            predictor_ema=None if is_ordering else ema,
            optimizer=optimizer.state_dict() if optimizer is not None else None,
            stage=stage,
            stage_update=stage_update,
            global_update=global_update,
            update=global_update,
            completed=completed,
            history=records,
            rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if dev.type == 'cuda' else None,
        )
        atomic_save(folder / (filename or ('final.pt' if final else 'last.pt')), payload)

    write_json(folder / f'execution-{time.time_ns()}.json', dict(
        identity=identity,
        allocation=os.environ.get('SLURM_JOB_ID'),
        device=torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu',
        parameters=sum(p.numel() for p in model.parameters()),
        train_sequences=len(x_cpu),
        stages=stages,
        sampling_mode=sampling_mode,
        resumed_update=global_update,
        debug=debug,
    ))

    ctx = (
        NullTracker() if debug else make_tracker(
            c, output_dir=folder, name=arm['name'], run_id=f"{run_prefix}-{identity[:16]}",
        )
    )

    margin = float(settings['checkpoint_margin_seconds'])
    batch_size = int(settings['batch_size'])
    microbatch = int(settings['microbatch'])
    min_lr_ratio = float(settings['min_lr_ratio'])
    grad_clip = float(settings['gradient_clip'])
    amp_enabled = bool(settings['mixed_precision']) and dev.type == 'cuda'
    ema_decay = float(c['flow']['ema_decay'])
    save_every = int(settings['save_every'])
    log_every = int(settings['log_every'])
    snapshots = set(settings.get('snapshot_updates', []))
    seed_stride = int(settings['stage_seed_stride'])

    with ctx as tracking:
        if (model.representation is not None
                and model.representation.kind in ('pca', 'linear_vamp')
                and 'representation' in stages and 'representation' not in completed):
            if time.time() > deadline - margin:
                save()
                return False
            details = fit_linear_representation(model.representation, input_cpu, c)
            write_json(folder / 'linear-fit.json', details)
            completed.append('representation')
            save()

        for stage_index, stage in enumerate(stages):
            if stage in completed:
                continue
            start = int(previous['stage_update']) if previous is not None and previous['stage'] == stage else 0
            for p in model.parameters():
                p.requires_grad_(False)

            if stage == 'representation':
                parameters = model.representation.representation_parameters()
                count = len(x_dev) * wspec.train_origins
                batches = math.ceil(count / batch_size)
                total = batches * int(settings['repr_epochs'])
                warmup = batches * int(settings['warmup_epochs'])
                use_replacement = False
            elif stage == 'decoder':
                if latent is None:
                    latent = encode_batched(
                        model, inputs_dev, batch_size=int(settings['encode_batch_size']),
                    ).to(dev)
                if start == 0:
                    model.representation.reset_decoder(int(arm['seed']) + int(settings['decoder_seed_offset']))
                parameters = list(model.representation.decoder.parameters())
                count = len(x_dev) * wspec.train_origins
                batches = math.ceil(count / batch_size)
                total = batches * int(settings['decoder_epochs'])
                warmup = batches * int(settings['warmup_epochs'])
                use_replacement = False
            else:
                if is_ordering:
                    parameters = list(model.parameters())
                    count = len(x_dev)
                    total = int(settings['updates'])
                    warmup = int(settings['warmup'])
                    batches = math.ceil(count / batch_size)
                    use_replacement = sampling_mode == 'replacement'
                else:
                    if latent is None:
                        latent = encode_batched(
                            model, inputs_dev, batch_size=int(settings['encode_batch_size']),
                        ).to(dev)
                    if start == 0:
                        flat = latent.reshape(-1, model.dimension)
                        model.predictor.location.copy_(flat.mean(0))
                        model.predictor.scale.copy_(
                            flat.std(0, unbiased=False).clamp_min(
                                float(c['normalization']['predictor_scale_floor']),
                            ),
                        )
                    parameters = list(model.predictor.parameters())
                    if ema_module is not None and ema is None:
                        ema = {k: v.detach().clone() for k, v in ema_module.state_dict().items()}
                    if sampling_mode == 'transition':
                        count = len(x_dev) * wspec.horizon
                        batches = math.ceil(count / batch_size)
                        total = batches * int(settings['dynamics_epochs'])
                        warmup = batches * int(settings['warmup_epochs'])
                        use_replacement = False
                    else:
                        count = len(x_dev)
                        batches = math.ceil(count / batch_size)
                        total = int(settings['dynamics_updates'])
                        warmup = int(settings['dynamics_warmup'])
                        use_replacement = sampling_mode == 'replacement'

            for p in parameters:
                p.requires_grad_(True)
            optimizer = torch.optim.AdamW(
                parameters, lr=float(settings['lr']), weight_decay=float(settings['weight_decay']),
            )
            if start and previous is not None and previous.get('optimizer') is not None:
                optimizer.load_state_dict(previous['optimizer'])

            order, order_epoch = None, -1
            model.train()
            begin = time.monotonic()

            for stage_update in range(start + 1, total + 1):
                if time.time() > deadline - margin:
                    stage_update -= 1
                    save()
                    return False

                if use_replacement:
                    indices = torch.randint(count, (batch_size,), device=dev)
                else:
                    epoch, offset = divmod(stage_update - 1, batches)
                    if epoch != order_epoch:
                        order = np.random.default_rng(
                            int(arm['seed']) + seed_stride * stage_index + epoch,
                        ).permutation(count)
                        order_epoch = epoch
                    indices = torch.as_tensor(
                        order[offset * batch_size:(offset + 1) * batch_size], device=dev,
                    )

                lr = _cosine_lr(float(settings['lr']), stage_update, warmup, total, min_lr_ratio)
                for group in optimizer.param_groups:
                    group['lr'] = lr

                optimizer.zero_grad(set_to_none=True)
                chunks = indices.split(microbatch) if microbatch < len(indices) else (indices,)
                loss_total = 0.0
                score_accum = {}
                for chunk in chunks:
                    weight = len(chunk) / len(indices)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        chunk_loss, chunk_scores = stage_objective(
                            model, stage, c,
                            x=x_dev, inputs=inputs_dev, latent=latent, history=history_dev,
                            indices=chunk, update=stage_update, weights=weights,
                            rng=rng, source_groups=source_groups,
                            sampling_mode=sampling_mode,
                        )
                    (chunk_loss * weight).backward()
                    loss_total += float(chunk_loss.detach()) * weight
                    for k, v in chunk_scores.items():
                        val = float(v.detach()) if torch.is_tensor(v) else float(v)
                        score_accum[k] = score_accum.get(k, 0.0) + val * weight
                if teacher is not None and stage == 'dynamics' and stage_update % int(settings['teacher_every']) == 0:
                    t_idx = torch.randint(len(teacher['value']), (int(settings['teacher_batch']),), device=dev)
                    t_loss, t_scores = teacher_objective(
                        model, teacher, t_idx, response=arm['teacher'] == 'derivative', c=c,
                    )
                    t_loss.backward()
                    loss_total += float(t_loss.detach())
                    for k, v in t_scores.items():
                        score_accum[k] = float(v.detach()) if torch.is_tensor(v) else float(v)

                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, grad_clip))
                optimizer.step()
                if stage == 'dynamics' and ema_module is not None and ema is not None:
                    _update_ema(ema_module, ema, ema_decay)

                global_update += 1
                record = dict(
                    update=global_update, stage=stage, stage_update=stage_update,
                    loss=loss_total, gradient_norm=grad_norm, lr=lr, **score_accum,
                )
                records.append(record)
                if tracking is not None:
                    tracking.log(
                        {f'{stage}/{k}': v for k, v in record.items()
                         if k not in ('stage', 'update', 'stage_update')},
                        step=global_update,
                    )
                if stage_update == 1 or stage_update % save_every == 0 or stage_update == total:
                    save()
                    write_json(folder / 'progress.json', dict(
                        record, total_stage_updates=total, stages_completed=completed,
                        seconds_per_update=(time.monotonic() - begin) / max(1, stage_update - start),
                        updated=time.time(),
                    ))
                if stage_update == 1 or stage_update % log_every == 0 or stage_update == total:
                    print(arm['name'], stage, stage_update, '/', total, 'loss', record['loss'], flush=True)
                if stage == 'dynamics' and stage_update in snapshots:
                    save(filename=f'update-{stage_update}.pt')
                if max_updates is not None and global_update >= max_updates:
                    save()
                    return False

            completed.append(stage)
            save()
            previous = None

        model.eval()
        save(final=True)
        if not debug:
            cols = tuple(dict.fromkeys(k for r in records for k in r))
            write_table(
                ({k: r.get(k) for k in cols} for r in records),
                folder.parent, 'training', columns=cols,
            )
        write_json(folder / 'complete.json', dict(
            state='complete', identity=identity, updates=global_update,
            completed_stages=completed, debug=debug,
        ))
    return True
