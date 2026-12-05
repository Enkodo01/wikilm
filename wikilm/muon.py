"""Muon for the matrices inside the blocks, AdamW for everything else, in one optimizer.

Muon (Jordan et al., 2024) keeps a momentum of the gradient, like SGD, and replaces it by
the closest orthogonal matrix, U V^T for a momentum U S V^T: every direction moves by the
same amount, instead of a few dominant ones. The update is then scaled to the size of an
AdamW update (Liu et al., 2025), so both kinds of groups share the learning rate and the
weight decay.
"""

import math

import torch

# Quintic Newton-Schulz coefficients from Jordan et al. (2024): they push singular values
# in (0, 1] towards 1 in few steps, at the cost of landing anywhere in about [0.7, 1.2].
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately U V^T for g = U S V^T, with matmuls only.
    In bf16 on CUDA, or fp16 on GPUs without native bf16 like the T4: x is scaled below 1, so
    fp16 does not overflow. Apple chips have no native bf16 either, and it is 100 times slower
    there, so they stay in fp32."""
    a, b, c = NS_COEFFS
    if g.is_cuda:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
        x = g.bfloat16() if native else g.half()
    else:
        x = g.float()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.mT  # x x^T is then the smaller of the two products
    x = x / (x.norm() + 1e-7)  # the largest singular value is at most the Frobenius norm
    for _ in range(steps):
        xx = x @ x.mT
        x = a * x + (b * xx + c * xx @ xx) @ x
    if tall:
        x = x.mT
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Groups with use_muon=True hold 2D weights. Their "parts" gives the row sizes of the
    matrices fused in each weight (q, k and v in one projection), orthogonalized separately.
    The other groups are updated with AdamW."""

    def __init__(
        self,
        groups: list[dict],
        lr: float,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
    ):
        for group in groups:
            group.setdefault("use_muon", False)
            if group["use_muon"]:
                group.setdefault("parts", None)
                assert all(p.dim() == 2 for p in group["params"]), "Muon only takes matrices"
        defaults = dict(
            lr=lr,
            momentum=momentum,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)

    def _muon_step(self, group: dict):
        mu, lr = group["momentum"], group["lr"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["momentum"] = torch.zeros_like(p)
            buf = state["momentum"]
            buf.lerp_(p.grad, 1 - mu)
            g = p.grad.lerp(buf, mu)  # Nesterov: look one momentum step ahead
            parts = group["parts"] or (p.size(0),)
            update = torch.cat(
                [
                    # U V^T has an RMS of 1 / sqrt(max(rows, cols)), AdamW updates about 0.2.
                    orthogonalize(m, group["ns_steps"]) * 0.2 * math.sqrt(max(m.shape))
                    for m in g.split(parts, dim=0)
                ]
            )
            p.mul_(1 - lr * group["weight_decay"])
            p.add_(update, alpha=-lr)

    def _adamw_step(self, group: dict):
        (beta1, beta2), lr = group["betas"], group["lr"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.float32)
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            t = state["step"].item()
            m, v = state["exp_avg"], state["exp_avg_sq"]
            m.lerp_(p.grad, 1 - beta1)
            v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
            p.mul_(1 - lr * group["weight_decay"])
            # Same order of operations as torch.optim.AdamW.
            denom = (v.sqrt() / math.sqrt(1 - beta2**t)).add_(group["eps"])
            p.addcdiv_(m, denom, value=-lr / (1 - beta1**t))
