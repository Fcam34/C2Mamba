"""Reference implementation of the AAAI C2Mamba architecture.

This module follows the equations in:

    C2Mamba: Cross-Timescale Consistent State-Space Models for
    Long-Sequence Modeling

The implementation intentionally distinguishes the current model from the
earlier Fractal Mamba code:

* branch intervals are rate-scaled as ``delta_t / rho**n``;
* zero-order-hold input discretization uses the exact ``phi_1`` expression;
* adjacent hidden states use a representation-level consistency loss, not an
  operator commutator;
* each C2Mamba block contains the paper's local depth-wise convolution and
  SiLU gating branch;
* the cross-timescale map is used only while computing training losses.

Tensor layout is batch first: ``[batch, sequence, channels]``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


AuxLosses = Dict[str, torch.Tensor]


def _inverse_softplus(value: float) -> float:
    """Return x such that softplus(x) == value for a positive scalar."""
    if value <= 0.0:
        raise ValueError(f"value must be positive, got {value}")
    return math.log(math.expm1(value))


def _logit(value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError(f"value must lie in (0, 1), got {value}")
    return math.log(value / (1.0 - value))


def _phi1(value: torch.Tensor) -> torch.Tensor:
    """Stably evaluate phi_1(v) = expm1(v) / v element-wise."""
    small = value.abs() < 1e-4
    safe_value = torch.where(small, torch.ones_like(value), value)
    direct = torch.expm1(value) / safe_value
    series = 1.0 + value / 2.0 + value.square() / 6.0
    return torch.where(small, series, direct)


class RMSNorm(nn.Module):
    """Root-mean-square normalization over the last dimension."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.float().pow(2).mean(dim=-1, keepdim=True)
        scale = torch.rsqrt(scale + self.eps).to(dtype=x.dtype)
        return x * scale * self.weight.to(dtype=x.dtype)


class CausalDepthwiseConv1d(nn.Module):
    """Depth-wise 1-D convolution that preserves sequence length."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        *,
        causal: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if kernel_size <= 0:
            raise ValueError(f"kernel_size must be positive, got {kernel_size}")
        if not causal and kernel_size % 2 == 0:
            raise ValueError("non-causal convolution requires an odd kernel_size")

        self.kernel_size = kernel_size
        self.causal = causal
        padding = 0 if causal else kernel_size // 2
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected [B,T,D], got shape {tuple(x.shape)}")
        x_channels_first = x.transpose(1, 2)
        if self.causal and self.kernel_size > 1:
            x_channels_first = F.pad(
                x_channels_first,
                (self.kernel_size - 1, 0),
            )
        return self.conv(x_channels_first).transpose(1, 2)


class C2SSM(nn.Module):
    """Cross-timescale selective state-space module.

    For branch n:

        tau_n = rho**n
        delta_t^(n) = delta_t / tau_n
        Abar_t^(n) = exp(A * delta_t^(n))
        Bbar_t^(n) = phi_1(A * delta_t^(n)) * delta_t^(n) * Bc_t
        h_t^(n) = Abar_t^(n) * h_(t-1)^(n) + Bbar_t^(n) * u_t

    Every branch shares A and the input-dependent quantities. Only the state
    rate differs. The module scans every input token at every timescale.
    """

    def __init__(
        self,
        d_model: int,
        n_timescales: int = 16,
        *,
        init_rho: float = 2.0,
        learnable_rho: bool = False,
        init_fusion_decay: float = 0.7,
        init_decay_min: float = 0.1,
        init_decay_max: float = 1.0,
        use_skip: bool = True,
        enable_consistency: bool = True,
        cross_timescale_map_init: str = "identity",
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if n_timescales <= 0:
            raise ValueError(
                f"n_timescales must be positive, got {n_timescales}"
            )
        if init_rho <= 1.0:
            raise ValueError(f"init_rho must be greater than 1, got {init_rho}")
        if init_decay_min <= 0.0 or init_decay_max < init_decay_min:
            raise ValueError(
                "expected 0 < init_decay_min <= init_decay_max, got "
                f"{init_decay_min} and {init_decay_max}"
            )

        self.d_model = d_model
        self.n_timescales = n_timescales
        self.learnable_rho = learnable_rho
        self.use_skip = use_skip
        self.enable_consistency = enable_consistency

        # Selective quantities in Eq. (10) of the AAAI manuscript.
        self.input_projection = nn.Linear(d_model, d_model)
        self.input_coefficient_projection = nn.Linear(d_model, d_model)
        self.readout_projection = nn.Linear(d_model, d_model)
        self.step_projection = nn.Linear(d_model, d_model)

        # A = -softplus(A_log). Initialize positive decay magnitudes over a
        # log-spaced range so the shared kernel starts with varied channels.
        decay = torch.logspace(
            math.log10(init_decay_min),
            math.log10(init_decay_max),
            d_model,
        )
        self.A_log = nn.Parameter(torch.log(torch.expm1(decay)))

        if learnable_rho:
            self.rho_raw = nn.Parameter(
                torch.tensor(_inverse_softplus(init_rho - 1.0))
            )
            self.register_buffer("_fixed_rho", None)
        else:
            self.register_parameter("rho_raw", None)
            self.register_buffer("_fixed_rho", torch.tensor(float(init_rho)))

        self.fusion_decay_logit = nn.Parameter(
            torch.tensor(_logit(init_fusion_decay))
        )
        self.skip = nn.Parameter(torch.ones(d_model)) if use_skip else None

        if enable_consistency:
            self.cross_timescale_map = nn.Parameter(
                torch.empty(d_model, d_model)
            )
            self.reset_cross_timescale_map(cross_timescale_map_init)
        else:
            self.register_parameter("cross_timescale_map", None)

    @property
    def rho(self) -> torch.Tensor:
        if self.rho_raw is not None:
            return 1.0 + F.softplus(self.rho_raw)
        if self._fixed_rho is None:
            raise RuntimeError("fixed rho buffer is unexpectedly missing")
        return self._fixed_rho

    @torch.no_grad()
    def reset_cross_timescale_map(self, initialization: str) -> None:
        if self.cross_timescale_map is None:
            return
        if initialization == "identity":
            self.cross_timescale_map.copy_(torch.eye(self.d_model))
        elif initialization == "orthogonal":
            nn.init.orthogonal_(self.cross_timescale_map)
        elif initialization == "random":
            nn.init.normal_(self.cross_timescale_map, mean=0.0, std=0.02)
        else:
            raise ValueError(
                "cross_timescale_map_init must be one of "
                "{'identity', 'orthogonal', 'random'}, got "
                f"{initialization!r}"
            )

    def _timescale_parameters(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        index = torch.arange(
            self.n_timescales,
            device=device,
            dtype=dtype,
        )
        rho = self.rho.to(device=device, dtype=dtype)
        tau = rho.pow(index).view(1, self.n_timescales, 1)

        fusion_decay = torch.sigmoid(self.fusion_decay_logit)
        fusion_decay = fusion_decay.to(device=device, dtype=dtype)
        weights = fusion_decay.pow(index)
        weights = weights / weights.sum().clamp_min(torch.finfo(dtype).tiny)
        return tau, weights.view(1, self.n_timescales, 1)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_states: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the selective scan.

        Args:
            x: Locally mixed block features with shape ``[B,T,D]``.
            return_states: Return ``[B,T,N,D]`` states for training losses.
        """
        if x.ndim != 3:
            raise ValueError(f"expected [B,T,D], got shape {tuple(x.shape)}")
        batch, length, channels = x.shape
        if not x.is_floating_point():
            raise TypeError(f"C2SSM expects floating-point input, got {x.dtype}")
        if length <= 0:
            raise ValueError("sequence length must be positive")
        if channels != self.d_model:
            raise ValueError(
                f"input channels {channels} do not match d_model {self.d_model}"
            )

        u = self.input_projection(x)
        input_coefficient = self.input_coefficient_projection(x)
        readout = self.readout_projection(x)
        delta = F.softplus(self.step_projection(x))

        tau, fusion_weights = self._timescale_parameters(
            device=x.device,
            dtype=x.dtype,
        )
        transition_kernel = -F.softplus(self.A_log)
        transition_kernel = transition_kernel.to(device=x.device, dtype=x.dtype)
        transition_kernel = transition_kernel.view(1, 1, channels)

        state = x.new_zeros(batch, self.n_timescales, channels)
        outputs: List[torch.Tensor] = []
        states: Optional[List[torch.Tensor]] = [] if return_states else None

        for t in range(length):
            delta_t = delta[:, t, :].unsqueeze(1)
            delta_scaled = delta_t / tau
            exponent = transition_kernel * delta_scaled
            transition = torch.exp(exponent)

            coefficient_t = input_coefficient[:, t, :].unsqueeze(1)
            input_discrete = (
                _phi1(exponent) * delta_scaled * coefficient_t
            )
            u_t = u[:, t, :].unsqueeze(1)
            state = transition * state + input_discrete * u_t

            if states is not None:
                states.append(state)

            readout_t = readout[:, t, :].unsqueeze(1)
            output_t = (
                fusion_weights * (readout_t * state)
            ).sum(dim=1)
            if self.skip is not None:
                output_t = output_t + self.skip * u[:, t, :]
            outputs.append(output_t)

        output = torch.stack(outputs, dim=1)
        if states is None:
            return output, None
        return output, torch.stack(states, dim=1)

    def consistency_loss(self, states: torch.Tensor) -> torch.Tensor:
        """Mean squared adjacent-timescale state-alignment loss."""
        if self.cross_timescale_map is None:
            raise RuntimeError(
                "enable_consistency=False but consistency_loss was requested"
            )
        if states.ndim != 4:
            raise ValueError(
                f"expected states [B,T,N,D], got shape {tuple(states.shape)}"
            )
        if states.shape[-1] != self.d_model:
            raise ValueError(
                "state channels do not match the cross-timescale map: "
                f"{states.shape[-1]} vs. {self.d_model}"
            )
        if states.shape[-2] != self.n_timescales:
            raise ValueError(
                "state timescales do not match this module: "
                f"{states.shape[-2]} vs. {self.n_timescales}"
            )
        if self.n_timescales < 2:
            return states.new_zeros(())

        faster = states[:, :, :-1, :]
        slower = states[:, :, 1:, :]
        mapped_faster = F.linear(faster, self.cross_timescale_map)
        return F.mse_loss(mapped_faster, slower)

    def orthogonality_loss(self) -> torch.Tensor:
        """Return ||W^T W - I||_F^2 / d^2."""
        if self.cross_timescale_map is None:
            raise RuntimeError(
                "enable_consistency=False but orthogonality_loss was requested"
            )
        identity = torch.eye(
            self.d_model,
            device=self.cross_timescale_map.device,
            dtype=self.cross_timescale_map.dtype,
        )
        gram_residual = (
            self.cross_timescale_map.T @ self.cross_timescale_map - identity
        )
        return gram_residual.square().mean()


class C2MambaBlock(nn.Module):
    """RMSNorm -> local mixing -> C2-SSM -> SiLU gate -> residual."""

    def __init__(
        self,
        d_model: int,
        d_inner: Optional[int] = None,
        *,
        n_timescales: int = 16,
        init_rho: float = 2.0,
        learnable_rho: bool = False,
        init_fusion_decay: float = 0.7,
        conv_kernel_size: int = 3,
        causal_conv: bool = True,
        dropout: float = 0.0,
        use_skip: bool = True,
        enable_consistency: bool = True,
        cross_timescale_map_init: str = "identity",
    ) -> None:
        super().__init__()
        inner = d_model if d_inner is None else d_inner
        if inner <= 0:
            raise ValueError(f"d_inner must be positive, got {inner}")

        self.enable_consistency = enable_consistency
        self.norm = RMSNorm(d_model)
        self.state_branch_projection = nn.Linear(d_model, inner)
        self.gate_branch_projection = nn.Linear(d_model, inner)
        self.local_mixing = CausalDepthwiseConv1d(
            inner,
            kernel_size=conv_kernel_size,
            causal=causal_conv,
        )
        self.ssm = C2SSM(
            d_model=inner,
            n_timescales=n_timescales,
            init_rho=init_rho,
            learnable_rho=learnable_rho,
            init_fusion_decay=init_fusion_decay,
            use_skip=use_skip,
            enable_consistency=enable_consistency,
            cross_timescale_map_init=cross_timescale_map_init,
        )
        self.output_projection = nn.Linear(inner, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[AuxLosses]]:
        if x.ndim != 3:
            raise ValueError(f"expected [B,T,D], got shape {tuple(x.shape)}")

        normalized = self.norm(x)
        state_branch = self.state_branch_projection(normalized)
        state_branch = F.silu(self.local_mixing(state_branch))
        gate = F.silu(self.gate_branch_projection(normalized))

        need_states = return_aux and self.enable_consistency
        c2_output, states = self.ssm(
            state_branch,
            return_states=need_states,
        )
        update = self.output_projection(c2_output * gate)
        output = x + self.dropout(update)

        if not return_aux:
            return output, None

        aux: AuxLosses = {}
        if states is not None:
            aux["consistency_loss"] = self.ssm.consistency_loss(states)
            aux["orthogonality_loss"] = self.ssm.orthogonality_loss()
        return output, aux


class C2MambaEncoder(nn.Module):
    """Stacked C2Mamba blocks operating on an embedded sequence."""

    def __init__(
        self,
        d_model: int,
        n_layers: int = 4,
        d_inner: Optional[int] = None,
        **block_kwargs,
    ) -> None:
        super().__init__()
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        self.blocks = nn.ModuleList(
            [
                C2MambaBlock(
                    d_model=d_model,
                    d_inner=d_inner,
                    **block_kwargs,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[AuxLosses]]:
        aux_sum: AuxLosses = {}
        for block in self.blocks:
            x, block_aux = block(x, return_aux=return_aux)
            if block_aux is not None:
                for name, value in block_aux.items():
                    if name in aux_sum:
                        aux_sum[name] = aux_sum[name] + value
                    else:
                        aux_sum[name] = value

        x = self.final_norm(x)
        return x, aux_sum if return_aux else None


class C2Mamba(nn.Module):
    """Input projection followed by a C2Mamba encoder."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_layers: int = 4,
        d_inner: Optional[int] = None,
        **block_kwargs,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        self.input_projection = nn.Linear(input_dim, d_model)
        self.encoder = C2MambaEncoder(
            d_model=d_model,
            n_layers=n_layers,
            d_inner=d_inner,
            **block_kwargs,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[AuxLosses]]:
        if x.ndim != 3:
            raise ValueError(f"expected [B,T,D], got shape {tuple(x.shape)}")
        return self.encoder(
            self.input_projection(x),
            return_aux=return_aux,
        )


class AttentionMILPool(nn.Module):
    """Attention pooling used by the WSI MIL prediction head."""

    def __init__(self, d_model: int, attention_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden = max(1, d_model // 2) if attention_dim is None else attention_dim
        self.feature_projection = nn.Linear(d_model, hidden)
        self.score_projection = nn.Linear(hidden, 1, bias=False)

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"expected [B,T,D], got shape {tuple(x.shape)}")
        scores = self.score_projection(
            torch.tanh(self.feature_projection(x))
        ).squeeze(-1)
        attention = torch.softmax(scores, dim=1)
        pooled = torch.einsum("bt,btd->bd", attention, x)
        return pooled, attention


class C2MambaMILClassifier(nn.Module):
    """C2Mamba with the main paper's attention-based WSI MIL head."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_classes: int,
        *,
        n_layers: int = 4,
        d_inner: Optional[int] = None,
        attention_dim: Optional[int] = None,
        head_dropout: float = 0.0,
        **block_kwargs,
    ) -> None:
        super().__init__()
        if n_classes <= 0:
            raise ValueError(f"n_classes must be positive, got {n_classes}")
        self.backbone = C2Mamba(
            input_dim=input_dim,
            d_model=d_model,
            n_layers=n_layers,
            d_inner=d_inner,
            **block_kwargs,
        )
        self.pool = AttentionMILPool(d_model, attention_dim=attention_dim)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
        return_attention: bool = False,
    ):
        sequence, aux = self.backbone(x, return_aux=return_aux)
        pooled, attention = self.pool(sequence)
        logits = self.head(pooled)
        if return_attention:
            return logits, aux, attention
        return logits, aux


def compute_total_loss(
    task_loss: torch.Tensor,
    aux: Optional[AuxLosses],
    *,
    lambda_cts: float = 0.1,
    lambda_ortho: float = 1e-3,
) -> torch.Tensor:
    """Compose task, cross-timescale, and orthogonality losses."""
    if aux is None:
        return task_loss
    total = task_loss
    if "consistency_loss" in aux:
        total = total + lambda_cts * aux["consistency_loss"]
    if "orthogonality_loss" in aux:
        total = total + lambda_ortho * aux["orthogonality_loss"]
    return total


def _sanity_check() -> None:
    torch.manual_seed(0)
    batch, length, input_dim = 2, 32, 24
    n_classes = 3

    features = torch.randn(batch, length, input_dim)
    targets = torch.randint(0, n_classes, (batch,))
    model = C2MambaMILClassifier(
        input_dim=input_dim,
        d_model=32,
        n_classes=n_classes,
        n_layers=2,
        d_inner=48,
        n_timescales=4,
        init_rho=2.0,
        conv_kernel_size=3,
        dropout=0.1,
        enable_consistency=True,
    )

    logits, aux, attention = model(
        features,
        return_aux=True,
        return_attention=True,
    )
    task_loss = F.cross_entropy(logits, targets)
    total_loss = compute_total_loss(task_loss, aux)
    total_loss.backward()

    print("logits:", tuple(logits.shape))
    print("attention:", tuple(attention.shape))
    print("attention sums:", attention.sum(dim=1).detach())
    print("task loss:", float(task_loss.detach()))
    if aux is not None:
        for name, value in aux.items():
            print(f"{name}:", float(value.detach()))
    print("total loss:", float(total_loss.detach()))


if __name__ == "__main__":
    _sanity_check()
