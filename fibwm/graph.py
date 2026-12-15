"""Replay a fixed-shape forward/backward pass. Sampling, clipping and AdamW stay eager."""

import os

import torch


class GraphStep:
    """For stateless training passes that mutate only gradients and the CUDA RNG.

    The caller clears gradients with set_to_none=True before every update.
    A new instance is needed when changing the model or the loss function.
    """

    def __init__(self, model, backward, *, supported=True):
        self.params = list(model.parameters())
        self.backward = backward
        self.mode = os.getenv("FIBWM_CUDA_GRAPHS", "auto")
        if self.mode not in ("auto", "on", "off"):
            raise ValueError("FIBWM_CUDA_GRAPHS must be auto, on or off")
        self.enabled = supported and self.mode != "off"
        self.key = None
        self.graph = None
        self.used = set()

    def __call__(self, window, warm, steps):
        key = (steps, window.shape, window.dtype, window.device)
        if key != self.key:
            self.key = key
            self._release()
            self.warmups = 0
            self.skip = not (self.enabled and window.is_cuda and (steps >= 16 or self.mode == "on"))
        if self.skip:
            return self.backward(window, warm)
        if self.graph is not None:
            return self._replay(window, warm)
        if self.warmups < 2:
            self.warmups += 1
            return self.backward(window, warm)
        return self._verify(window, warm, steps)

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

    def _verify(self, window, warm, steps):
        device = window.device
        before = torch.cuda.get_rng_state(device)
        reference = self.backward(window, warm)
        expected = [p.grad for p in self.params]
        after = torch.cuda.get_rng_state(device)
        try:
            for p in self.params:
                p.grad = None
            self.inputs = window.clone()
            self.warm = torch.tensor(float(warm), device=device)
            with torch.cuda.device(device):
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.loss = self.backward(self.inputs, self.warm)
            self.grads = [p.grad for p in self.params]
            torch.cuda.set_rng_state(before, device)
            result = self._replay(window, warm)
            same = (
                torch.equal(reference, result)
                and torch.equal(after, torch.cuda.get_rng_state(device))
                and all(
                    a is b or (a is not None and b is not None and torch.equal(a, b))
                    for a, b in zip(expected, self.grads)
                )
            )
            if not same:
                raise RuntimeError("Loss, gradients or CUDA RNG differ from eager execution")
        except RuntimeError as err:
            self._release()
            self.skip = True
            torch.cuda.set_rng_state(after, device)
            for p, grad in zip(self.params, expected):
                p.grad = grad
            print(f"CUDA Graphs disabled for {steps} steps: {err}", flush=True)
            return reference
        self.used.add(steps)
        print(f"CUDA Graphs verified for {steps} steps", flush=True)
        return result
