"""Replay a fixed-shape forward/backward pass. Sampling, clipping and AdamW stay eager."""

from functools import wraps
import importlib
import os
import sys
import warnings

import torch

from .codes import gram_indices


def compile_enabled(device):
    mode = os.getenv("FIBWM_COMPILE", "auto").lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError("FIBWM_COMPILE must be auto, on or off")
    if mode == "off" or not callable(getattr(torch, "compile", None)):
        return False
    if mode == "on":
        return True
    if sys.platform != "linux" or torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        importlib.import_module("triton")
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def _compile_method(module, name):
    """Compile a deterministic callable without registering another child module."""
    eager = getattr(module, name)
    if getattr(eager, "_fibwm_compiled", False):
        return

    def warn(err):
        warnings.warn(f"Inductor unavailable for {eager.__qualname__}, using eager: {err}",
                      RuntimeWarning, stacklevel=3)

    try:
        compiled = torch.compile(eager, backend="inductor", mode="default", fullgraph=True)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as err:
        warn(err)
        return

    @wraps(eager)
    def run(*args, **kwargs):
        # Inductor builds lazily on the first warmup for each input signature.
        # These regions have no RNG or side effects, so eager retry is safe.
        try:
            return compiled(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as err:
            setattr(module, name, eager)
            warn(err)
        return eager(*args, **kwargs)

    run._fibwm_compiled = True
    setattr(module, name, run)


def compile_hot_paths(model):
    """Leave spectral transforms and random draws outside Inductor and its cache."""
    if not compile_enabled(model.center.device):
        return
    if hasattr(torch, "_dynamo"):
        cfg = torch._dynamo.config
        cfg.cache_size_limit = max(int(getattr(cfg, "cache_size_limit", 8)), 64)
        if hasattr(cfg, "accumulated_cache_size_limit"):
            cfg.accumulated_cache_size_limit = max(int(cfg.accumulated_cache_size_limit), 256)
    # Materialize all index buffers outside Dynamo and graph capture.
    for n in (2, 4, 6, 8):
        gram_indices(n, model.center.device)
    _compile_method(model.encoder.update, "_mix")
    update = model.operator.update
    if model.cfg.dynamics == "flow_step":
        _compile_method(update, "_velocity_core")
    elif model.cfg.dynamics in ("free_energy", "fe_hybrid"):
        _compile_method(update, "_step_core")
        if update.aux is not None:
            _compile_method(update.aux, "_fields")
            _compile_method(update.aux, "_relax")
    elif model.cfg.multi_rate:
        _compile_method(update, "_fields")
        _compile_method(update, "_relax")
    else:
        _compile_method(update, "_mix")
    _compile_method(model.decoder.mix, "_mix")


def graphs_enabled():
    return os.environ.get("FIBWM_CUDA_GRAPHS", "").lower() != "off"


def warmup(device, fn, *args):
    """Warm up kernels and library handles on a non-default stream."""
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            return fn(*args)
    finally:
        current.wait_stream(stream)


class GraphStep:
    """For stateless training passes that mutate only gradients and the CUDA RNG.

    The caller clears gradients with set_to_none=True before every update.
    A new instance is needed when changing the model or the loss function.
    """

    def __init__(self, model, backward):
        self.params = list(model.parameters())
        self.backward = backward
        self.enabled = graphs_enabled()
        self.key = None
        self.graph = None
        self.used = set()

    def __call__(self, window, warm, steps, *, on_oom=None):
        key = (steps, window.shape, window.dtype, window.device)
        if key != self.key:
            if self.key is not None:
                self._release()
                if self.key[-1].type == "cuda":
                    torch.cuda.empty_cache()
            self.key = key
            self.warmups = 0
            self.skip = not (self.enabled and window.is_cuda)
        if self.graph is not None:
            return self._replay(window, warm)

        while True:
            # A failed warmup may already have drawn noise. Retry the same
            # update, with clean gradients and the original generator state.
            capturing = not self.skip and self.warmups >= 2
            if self.skip and (on_oom is None or not window.is_cuda):
                return self.backward(window, warm)
            before = torch.cuda.get_rng_state(window.device)
            try:
                if self.skip:
                    return self.backward(window, warm)
                if not capturing:
                    result = warmup(window.device, self.backward, window, warm)
                    self.warmups += 1
                    return result
                return self._capture(window, warm, steps)
            except RuntimeError as err:
                # capture_end can mask the original allocation error.
                cause = err
                while cause.__context__ is not None:
                    cause = cause.__context__
                oom = any(isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
                          for e in (err, cause))
                del cause
                if not capturing and not (oom and on_oom):
                    raise
                message = str(err)
            # Drop the exception traceback before freeing the private pool.
            for param in self.params:
                param.grad = None
            self._release()
            torch.cuda.set_rng_state(before, window.device)
            torch.cuda.empty_cache()
            if oom and on_oom is not None:
                on_oom()
                on_oom = None
                print(f"Retrying {steps} steps with full checkpointing", flush=True)
                continue
            self.skip = True
            print(f"CUDA Graphs disabled for {steps} steps: {message}", flush=True)

    @property
    def active(self):
        return self.graph is not None

    def _release(self):
        self.graph = self.grads = self.inputs = self.warm = self.loss = None

    def _replay(self, window, warm):
        self.inputs.copy_(window)
        self.warm.fill_(warm)
        self.graph.replay()
        # zero_grad(None) drops the Python references. The graph writes the same
        # buffers each time, including accumulation across all truncated chunks.
        for param, grad in zip(self.params, self.grads):
            param.grad = grad
        return self.loss.clone()

    def _capture(self, window, warm, steps):
        self.inputs = window.clone()
        self.warm = torch.tensor(float(warm), device=window.device)
        with torch.cuda.device(window.device):
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss = self.backward(self.inputs, self.warm)
        self.grads = [p.grad for p in self.params]
        result = self._replay(window, warm)
        self.used.add(steps)
        print(f"CUDA Graphs captured for {steps} steps", flush=True)
        return result
