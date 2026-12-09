import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Linear layer with a frozen base projection and trainable low-rank delta.

    Matches pix2gestalt_cocoaeval_copy's ldm/modules/attention.py::LoRALinear
    numerically (same scale = alpha/rank, same zero-init on the up-projection,
    same dropout placement on the LoRA branch input only). Parameter names
    (lora_A/lora_B here vs lora_down/lora_up there) are kept as-is rather than
    renamed to match, since renaming would silently break `strict=False`
    checkpoint loading for every LoRA checkpoint already trained under this
    name (old lora_A/B keys would be dropped as "unexpected" and the freshly
    re-initialised lora_A/B would look "missing" and just keep their random/
    zero init — no crash, no warning users would notice, just a silently
    untrained adapter). The math is identical either way; only the names differ.
    """

    def __init__(self, linear: nn.Linear, rank: int = 4, alpha: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")

        self.linear = linear
        for param in self.linear.parameters():
            param.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(rank, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, rank))
        self.scale = float(alpha) / float(rank)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scale


def inject_lora_into_attention(
    unet: nn.Module, rank: int = 4, alpha: float = 4.0, dropout: float = 0.0
) -> int:
    """Patch q/k/v projections in every CrossAttention module with LoRA.

    Coverage matches pix2gestalt_cocoaeval_copy's enable_lora() (q/k/v only,
    NOT the output projection) rather than the previous q/k/v/out coverage —
    this was changed specifically to align with that codebase for reproduction
    purposes. If you want the wider q/k/v/out coverage back, also uncomment
    the to_out line below and update the "* 3" -> "* 4" log line in ddpm.py.
    """
    from ldm.modules.attention import CrossAttention

    count = 0
    for module in unet.modules():
        if isinstance(module, CrossAttention):
            module.to_q = LoRALinear(module.to_q, rank=rank, alpha=alpha, dropout=dropout)
            module.to_k = LoRALinear(module.to_k, rank=rank, alpha=alpha, dropout=dropout)
            module.to_v = LoRALinear(module.to_v, rank=rank, alpha=alpha, dropout=dropout)
            # module.to_out[0] = LoRALinear(module.to_out[0], rank=rank, alpha=alpha, dropout=dropout)
            count += 1
    return count
