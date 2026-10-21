import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift


class FakeActivationQuantizer(nn.Module):
    """Symmetric per-tensor fake activation quantizer.

    This module supports two scaling modes:

    ``dynamic``
        Recompute an absmax scale from the current activation tensor on every
        call.  This is useful as an accuracy upper bound, but it requires a
        runtime reduction to determine the scale.

    ``fixed``
        Use one scale determined during a separate calibration pass.  During
        calibration the quantizer only observes activations and returns them
        unchanged.  ``freeze_calibration()`` converts the observed range to a
        fixed scale that is reused for all later inference calls.

    Buffers are intentionally non-persistent so existing LeWM checkpoints can
    still be loaded strictly.  Calibration scales can be saved/loaded through
    the helper methods added to ``LeWM`` in lewm_relative.py.
    """

    _is_fake_activation_quantizer = True

    def __init__(
        self,
        name: str,
        bits: int = 8,
        scale_mode: str = 'fixed',
        enabled: bool = False,
        eps: float = 1e-12,
    ):
        super().__init__()
        self.name = name
        self.eps = eps
        self.enabled = enabled
        self.calibrating = False
        self.calibrated = False

        self.register_buffer(
            'scale', torch.tensor(1.0, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            'observed_max_abs',
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            'sum_call_max_abs',
            torch.tensor(0.0, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            'num_observations',
            torch.tensor(0, dtype=torch.long),
            persistent=False,
        )

        self.configure(enabled=enabled, bits=bits, scale_mode=scale_mode)

    def configure(self, *, enabled: bool, bits: int, scale_mode: str):
        if bits < 2:
            raise ValueError('Activation fake quantization requires bits >= 2.')
        if scale_mode not in {'dynamic', 'fixed'}:
            raise ValueError(
                f"scale_mode must be 'dynamic' or 'fixed', got {scale_mode!r}"
            )

        changed = (
            getattr(self, 'bits', None) != bits
            or getattr(self, 'scale_mode', None) != scale_mode
        )
        self.enabled = enabled
        self.bits = bits
        self.scale_mode = scale_mode
        self.qmax = 2 ** (bits - 1) - 1
        self.qmin = -self.qmax

        if changed:
            self.reset_calibration()

    @torch.no_grad()
    def reset_calibration(self):
        self.observed_max_abs.zero_()
        self.sum_call_max_abs.zero_()
        self.num_observations.zero_()
        self.scale.fill_(1.0)
        self.calibrating = False
        self.calibrated = False

    @torch.no_grad()
    def begin_calibration(self, reset: bool = True):
        if not self.enabled or self.scale_mode != 'fixed':
            return
        if reset:
            self.reset_calibration()
        self.calibrating = True

    @torch.no_grad()
    def _observe(self, x):
        if x.numel() == 0:
            return
        call_max = x.detach().float().abs().amax()
        if not torch.isfinite(call_max):
            raise RuntimeError(
                f'Non-finite activation encountered while calibrating {self.name}'
            )
        self.observed_max_abs.copy_(
            torch.maximum(self.observed_max_abs, call_max)
        )
        self.sum_call_max_abs.add_(call_max.double())
        self.num_observations.add_(1)

    @torch.no_grad()
    def freeze_calibration(self):
        if not self.enabled or self.scale_mode != 'fixed':
            return
        if self.num_observations.item() == 0:
            raise RuntimeError(
                f'Quantizer {self.name!r} saw no activations during calibration.'
            )
        scale = torch.clamp(self.observed_max_abs / self.qmax, min=self.eps)
        self.scale.copy_(scale)
        self.calibrating = False
        self.calibrated = True

    @torch.no_grad()
    def load_fixed_scale(self, scale: float):
        if scale <= 0:
            raise ValueError(f'Invalid scale {scale} for {self.name}')
        self.scale.fill_(float(scale))
        self.calibrating = False
        self.calibrated = True

    def _fake_quantize(self, x, scale):
        # Keep the original tensor dtype/device.  Round/clamp emulate the
        # integer code; multiplication by scale emulates dequantization.
        scale = scale.to(dtype=x.dtype, device=x.device)
        q = torch.round(x / scale)
        q = torch.clamp(q, self.qmin, self.qmax)
        return q * scale

    def forward(self, x):
        if not self.enabled:
            return x

        if self.calibrating:
            self._observe(x)
            return x

        if self.scale_mode == 'dynamic':
            # One per-tensor scale for this invocation.  The max is detached
            # because this is an inference-only PTQ experiment.
            max_abs = x.detach().float().abs().amax()
            if not torch.isfinite(max_abs):
                raise RuntimeError(
                    f'Non-finite activation encountered in {self.name}'
                )
            scale = torch.clamp(max_abs / self.qmax, min=self.eps)
            return self._fake_quantize(x, scale)

        if not self.calibrated:
            raise RuntimeError(
                f'Fixed-scale quantizer {self.name!r} has not been calibrated. '
                'Call begin_activation_calibration(), run representative '
                'rollouts, then end_activation_calibration().'
            )
        return self._fake_quantize(x, self.scale)

    def stats(self):
        n = int(self.num_observations.item())
        mean_call_max = (
            float(self.sum_call_max_abs.item()) / n if n > 0 else None
        )
        return {
            'name': self.name,
            'enabled': self.enabled,
            'bits': self.bits,
            'scale_mode': self.scale_mode,
            'calibrating': self.calibrating,
            'calibrated': self.calibrated,
            'scale': float(self.scale.item()) if self.calibrated else None,
            'observed_max_abs': (
                float(self.observed_max_abs.item()) if n > 0 else None
            ),
            'mean_call_max_abs': mean_call_max,
            'num_observations': n,
        }


class FeedForward(nn.Module):
    """FeedForward network used in Transformers."""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        # Keep the original Sequential layout so checkpoint parameter names
        # (mlp.net.1.weight and mlp.net.4.weight) remain unchanged.
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.act_quant_fc1 = FakeActivationQuantizer('ffn.fc1_input')
        self.act_quant_fc2 = FakeActivationQuantizer('ffn.fc2_input')

    def configure_quantization(self, experiment_a, bits, scale_mode):
        self.act_quant_fc1.configure(
            enabled=experiment_a, bits=bits, scale_mode=scale_mode
        )
        self.act_quant_fc2.configure(
            enabled=experiment_a, bits=bits, scale_mode=scale_mode
        )

    def forward(self, x):
        x = self.net[0](x)          # LayerNorm
        x = self.act_quant_fc1(x)   # A: input to FFN1
        x = self.net[1](x)          # Linear dim -> hidden_dim
        x = self.net[2](x)          # GELU
        x = self.net[3](x)          # Dropout
        x = self.act_quant_fc2(x)   # A: input to FFN2
        x = self.net[4](x)          # Linear hidden_dim -> dim
        x = self.net[5](x)          # Dropout
        return x


class Attention(nn.Module):
    """Scaled dot-product attention with learned relative position bias.

    Relative distance is defined as ``query_position - key_position``.
    For a causal context window of length ``max_context=3``, each head learns
    three scalars: bias[0] (self), bias[1] (one step back), and bias[2]
    (two steps back).  Position is therefore applied to attention logits and
    is not baked into K/V, which makes the representation compatible with a
    sliding KV cache.
    """

    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        dropout=0.0,
        max_context=3,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.max_context = max_context
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

        # One independently learned relative-position table per attention head.
        # For LeWM (max_context=3): [self, one-back, two-back].
        # Zero initialization begins from ordinary content-only attention and
        # lets training learn how much each temporal offset should matter.
        self.relative_position_bias = nn.Parameter(
            torch.zeros(heads, max_context)
        )

        # Experiment A: quantize activation operands of the MAC-heavy linear
        # projections.  Experiment B: quantize only K/V values that are stored
        # in the cache; current-step K/V remain full precision until cached.
        self.act_quant_qkv_in = FakeActivationQuantizer('attn.qkv_input')
        self.act_quant_out_in = FakeActivationQuantizer('attn.out_input')
        self.kv_quant_k = FakeActivationQuantizer('attn.kv_cache_k')
        self.kv_quant_v = FakeActivationQuantizer('attn.kv_cache_v')

    def configure_quantization(
        self, experiment_a, experiment_b, bits, scale_mode
    ):
        self.act_quant_qkv_in.configure(
            enabled=experiment_a, bits=bits, scale_mode=scale_mode
        )
        self.act_quant_out_in.configure(
            enabled=experiment_a, bits=bits, scale_mode=scale_mode
        )
        self.kv_quant_k.configure(
            enabled=experiment_b, bits=bits, scale_mode=scale_mode
        )
        self.kv_quant_v.configure(
            enabled=experiment_b, bits=bits, scale_mode=scale_mode
        )

    def _project_qkv(self, x):
        """Normalize and project tokens to per-head Q, K and V."""
        # Preserve the extra LayerNorm present in the original LeWM code.
        x = self.norm(x)
        x = self.act_quant_qkv_in(x)  # A: INT8 operand to QKV projection
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(t, 'b t (h d) -> b h t d', h=self.heads)
            for t in (q, k, v)
        )
        return q, k, v

    def _prefill_attn_mask(self, seq_len, dtype, device):
        """Return causal + relative-bias mask for a full prefill sequence.

        The returned tensor has shape (1, heads, L, L).  Since PyTorch SDPA
        does not combine ``is_causal=True`` with a user ``attn_mask`` in the
        documented equivalent implementation, the causal -inf entries and the
        learned relative biases are combined here and ``is_causal=False`` is
        used in the SDPA call.
        """
        if seq_len > self.max_context:
            raise ValueError(
                f'Attention sequence length {seq_len} exceeds '
                f'max_context={self.max_context}'
            )

        q_pos = torch.arange(seq_len, device=device)[:, None]
        k_pos = torch.arange(seq_len, device=device)[None, :]
        rel = q_pos - k_pos  # >= 0 is causal / past-or-current
        causal = rel >= 0

        # Upper-triangular entries will be masked, so clamp only to make them
        # safe indices into the non-negative relative-bias table.
        rel_idx = rel.clamp(min=0, max=self.max_context - 1)
        bias = self.relative_position_bias[:, rel_idx]  # (heads, L, L)
        bias = bias.to(dtype=dtype).unsqueeze(0)  # (1, heads, L, L)
        bias = bias.masked_fill(
            ~causal.unsqueeze(0).unsqueeze(0), float('-inf')
        )
        return bias

    def _decode_attn_bias(self, key_len, dtype, device):
        """Return relative bias for one new query attending to cached K/V.

        If key_len=3, the keys are [oldest, previous, current], so the
        relative distances from the current query are [2, 1, 0].
        Shape: (1, heads, 1, key_len).
        """
        if key_len > self.max_context:
            raise ValueError(
                f'KV cache produced key length {key_len}, but '
                f'max_context={self.max_context}'
            )

        rel_idx = torch.arange(
            key_len - 1, -1, -1, device=device, dtype=torch.long
        )
        bias = self.relative_position_bias[:, rel_idx]  # (heads, S)
        return bias.to(dtype=dtype).unsqueeze(0).unsqueeze(2)

    def _prefill_cache(self, k, v):
        """Initialize the cache and apply experiment-B storage quantization."""
        cache_len = max(self.max_context - 1, 0)
        if cache_len == 0:
            k_cache, v_cache = k[:, :, :0], v[:, :, :0]
        else:
            k_cache = k[:, :, -cache_len:]
            v_cache = v[:, :, -cache_len:]

        # B quantizes what is actually written to cache.  During calibration
        # these calls only collect statistics and return the FP tensors.
        return {
            'k': self.kv_quant_k(k_cache),
            'v': self.kv_quant_v(v_cache),
        }

    def _update_cache(self, kv_cache, k_new, v_new):
        """Append one newly produced K/V token without requantizing old entries.

        This distinction matters in dynamic-scaling experiments: an already
        cached token keeps the value produced with the scale that was used when
        it was written rather than being requantized under every later scale.
        """
        cache_len = max(self.max_context - 1, 0)
        if cache_len == 0:
            return {'k': k_new[:, :, :0], 'v': v_new[:, :, :0]}

        k_store = self.kv_quant_k(k_new)
        v_store = self.kv_quant_v(v_new)
        if kv_cache is None or kv_cache['k'].size(2) == 0:
            return {
                'k': k_store[:, :, -cache_len:],
                'v': v_store[:, :, -cache_len:],
            }

        return {
            'k': torch.cat([kv_cache['k'], k_store], dim=2)[:, :, -cache_len:],
            'v': torch.cat([kv_cache['v'], v_store], dim=2)[:, :, -cache_len:],
        }

    def forward(self, x, causal=True):
        """Full-sequence attention used during ordinary training/inference.

        x: (B, T, D)
        """
        q, k, v = self._project_qkv(x)
        drop = self.dropout if self.training else 0.0

        if causal:
            attn_mask = self._prefill_attn_mask(
                q.size(-2), q.dtype, q.device
            )
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=drop,
                is_causal=False,
            )
        else:
            # LeWM uses causal attention. Keep a content-only fallback for
            # callers that explicitly request non-causal attention.
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=drop, is_causal=False
            )

        out = rearrange(out, 'b h t d -> b t (h d)')
        out = self.act_quant_out_in(out)  # A: input to attention out projection
        return self.to_out(out)

    def prefill(self, x):
        """Full causal attention pass that also initializes the KV cache."""
        q, k, v = self._project_qkv(x)
        drop = self.dropout if self.training else 0.0
        attn_mask = self._prefill_attn_mask(q.size(-2), q.dtype, q.device)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop,
            is_causal=False,
        )
        out = rearrange(out, 'b h t d -> b t (h d)')
        out = self.act_quant_out_in(out)  # A
        return self.to_out(out), self._prefill_cache(k, v)

    def decode(self, x, kv_cache):
        """Decode one new token using cached K/V from previous tokens.

        x: (B, 1, D)
        kv_cache: {'k': (B,H,S_cache,Dh), 'v': same}
        """
        if x.size(1) != 1:
            raise ValueError(
                f'Attention.decode expects one token, got shape {tuple(x.shape)}'
            )

        q, k_new, v_new = self._project_qkv(x)
        drop = self.dropout if self.training else 0.0

        if kv_cache is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = torch.cat([kv_cache['k'], k_new], dim=2)
            v_all = torch.cat([kv_cache['v'], v_new], dim=2)

        # Every stored key is past-or-current, so there is no causal mask here.
        # The floating-point attn_mask is exactly the learned relative bias.
        attn_bias = self._decode_attn_bias(
            k_all.size(2), q.dtype, q.device
        )
        out = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=attn_bias,
            dropout_p=drop,
            is_causal=False,
        )
        out = rearrange(out, 'b h t d -> b t (h d)')
        out = self.act_quant_out_in(out)  # A
        new_cache = self._update_cache(kv_cache, k_new, v_new)
        return self.to_out(out), new_cache


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(
        self,
        dim,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        max_context=3,
    ):
        super().__init__()

        self.attn = Attention(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            max_context=max_context,
        )
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

        self.act_quant_adaln_in = FakeActivationQuantizer('adaln.linear_input')
        self.residual_quant_attn = FakeActivationQuantizer('residual.post_attn')
        self.residual_quant_mlp = FakeActivationQuantizer('residual.post_mlp')

    def configure_quantization(
        self, experiment_a, experiment_b, experiment_c, bits, scale_mode
    ):
        
        #print(experiment_a, experiment_b, experiment_c, bits, scale_mode)

        self.attn.configure_quantization(
            experiment_a, experiment_b, bits, scale_mode
        )
        self.mlp.configure_quantization(experiment_a, bits, scale_mode)
        self.act_quant_adaln_in.configure(
            enabled=experiment_a, bits=bits, scale_mode=scale_mode
        )
        self.residual_quant_attn.configure(
            enabled=experiment_c, bits=bits, scale_mode=scale_mode
        )
        self.residual_quant_mlp.configure(
            enabled=experiment_c, bits=bits, scale_mode=scale_mode
        )

    def _modulation(self, c):
        # Keep the original Sequential parameter names.  Experiment A inserts
        # fake quantization between SiLU and the AdaLN linear layer.
        c = self.adaLN_modulation[0](c)
        c = self.act_quant_adaln_in(c)
        c = self.adaLN_modulation[1](c)
        return c.chunk(6, dim=-1)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self._modulation(c)
        )
        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )
        x = self.residual_quant_attn(x)  # C: stored/passed residual stream
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        x = self.residual_quant_mlp(x)   # C
        return x

    def prefill(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self._modulation(c)
        )
        attn_out, kv_cache = self.attn.prefill(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )
        x = x + gate_msa * attn_out
        x = self.residual_quant_attn(x)  # C
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        x = self.residual_quant_mlp(x)   # C
        return x, kv_cache

    def decode(self, x, c, kv_cache):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self._modulation(c)
        )
        attn_out, new_kv_cache = self.attn.decode(
            modulate(self.norm1(x), shift_msa, scale_msa), kv_cache
        )
        x = x + gate_msa * attn_out
        x = self.residual_quant_attn(x)  # C
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        x = self.residual_quant_mlp(x)   # C
        return x, new_kv_cache


class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(
        self,
        dim,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        max_context=3,
    ):
        super().__init__()

        self.attn = Attention(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            max_context=max_context,
        )
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.residual_quant_attn = FakeActivationQuantizer('residual.post_attn')
        self.residual_quant_mlp = FakeActivationQuantizer('residual.post_mlp')

    def configure_quantization(
        self, experiment_a, experiment_b, experiment_c, bits, scale_mode
    ):
        self.attn.configure_quantization(
            experiment_a, experiment_b, bits, scale_mode
        )
        self.mlp.configure_quantization(experiment_a, bits, scale_mode)
        self.residual_quant_attn.configure(
            enabled=experiment_c, bits=bits, scale_mode=scale_mode
        )
        self.residual_quant_mlp.configure(
            enabled=experiment_c, bits=bits, scale_mode=scale_mode
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = self.residual_quant_attn(x)
        x = x + self.mlp(self.norm2(x))
        x = self.residual_quant_mlp(x)
        return x

    def prefill(self, x):
        attn_out, kv_cache = self.attn.prefill(self.norm1(x))
        x = x + attn_out
        x = self.residual_quant_attn(x)
        x = x + self.mlp(self.norm2(x))
        x = self.residual_quant_mlp(x)
        return x, kv_cache

    def decode(self, x, kv_cache):
        attn_out, new_kv_cache = self.attn.decode(self.norm1(x), kv_cache)
        x = x + attn_out
        x = self.residual_quant_attn(x)
        x = x + self.mlp(self.norm2(x))
        x = self.residual_quant_mlp(x)
        return x, new_kv_cache


class Transformer(nn.Module):
    """Standard Transformer with support for AdaLN-zero blocks"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        block_class=Block,
        max_context=3,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        for _ in range(depth):
            self.layers.append(
                block_class(
                    hidden_dim,
                    heads,
                    dim_head,
                    mlp_dim,
                    dropout=dropout,
                    max_context=max_context,
                )
            )

    def configure_quantization(
        self, experiment_a, experiment_b, experiment_c, bits, scale_mode
    ):
        for block in self.layers:
            block.configure_quantization(
                experiment_a,
                experiment_b,
                experiment_c,
                bits,
                scale_mode,
            )

    def forward(self, x, c=None):
        x = self.input_proj(x)

        if c is not None:
            c = self.cond_proj(c)

        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = self.norm(x)
        x = self.output_proj(x)
        return x

    def prefill(self, x, c=None):
        """Run a full context and return one K/V cache per layer."""
        x = self.input_proj(x)
        if c is not None:
            c = self.cond_proj(c)

        kv_caches = []
        for block in self.layers:
            if isinstance(block, Block):
                x, cache = block.prefill(x)
            else:
                x, cache = block.prefill(x, c)
            kv_caches.append(cache)

        x = self.norm(x)
        x = self.output_proj(x)
        return x, kv_caches

    def decode(self, x, c, kv_caches):
        """Run one new token using the layer-specific K/V caches."""
        if len(kv_caches) != len(self.layers):
            raise ValueError(
                f'Expected {len(self.layers)} layer caches, '
                f'got {len(kv_caches)}'
            )

        x = self.input_proj(x)
        if c is not None:
            c = self.cond_proj(c)

        new_caches = []
        for block, cache in zip(self.layers, kv_caches):
            if isinstance(block, Block):
                x, new_cache = block.decode(x, cache)
            else:
                x, new_cache = block.decode(x, c, cache)
            new_caches.append(new_cache)

        x = self.norm(x)
        x = self.output_proj(x)
        return x, new_caches


class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.smoothed_dim = smoothed_dim
        self.emb_dim = emb_dim
        self.mlp_scale = mlp_scale
        self.patch_embed = nn.Conv1d(
            input_dim, smoothed_dim, kernel_size=1, stride=1
        )
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )
        self.act_quant_patch_in = FakeActivationQuantizer(
            'action_encoder.patch_input'
        )
        self.act_quant_fc1_in = FakeActivationQuantizer(
            'action_encoder.fc1_input'
        )
        self.act_quant_fc2_in = FakeActivationQuantizer(
            'action_encoder.fc2_input'
        )

    def configure_quantization(self, experiment_a, bits, scale_mode):
        for quant in (
            self.act_quant_patch_in,
            self.act_quant_fc1_in,
            self.act_quant_fc2_in,
        ):
            quant.configure(
                enabled=experiment_a, bits=bits, scale_mode=scale_mode
            )

    def forward(self, x):
        """
        x: (B, T, D)
        """
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.act_quant_patch_in(x)  # A: Conv1d input
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.act_quant_fc1_in(x)    # A: first Linear input
        x = self.embed[0](x)
        x = self.embed[1](x)            # SiLU
        x = self.act_quant_fc2_in(x)    # A: second Linear input
        x = self.embed[2](x)
        return x


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )
        self.act_quant_fc1_in = FakeActivationQuantizer('mlp.fc1_input')
        self.act_quant_fc2_in = FakeActivationQuantizer('mlp.fc2_input')

    def configure_quantization(self, experiment_a, bits, scale_mode):
        self.act_quant_fc1_in.configure(
            enabled=experiment_a, bits=bits, scale_mode=scale_mode
        )
        self.act_quant_fc2_in.configure(
            enabled=experiment_a, bits=bits, scale_mode=scale_mode
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        x = self.act_quant_fc1_in(x)  # A: pred_proj FC1 input when enabled
        x = self.net[0](x)
        x = self.net[1](x)            # normalization (e.g. BatchNorm)
        x = self.net[2](x)            # activation (e.g. GELU)
        x = self.act_quant_fc2_in(x)  # A: pred_proj FC2 input when enabled
        x = self.net[3](x)
        return x


class Predictor(nn.Module):
    """Autoregressive predictor for next-step embedding prediction.

    Absolute slot embeddings are intentionally removed. Temporal position is
    represented by per-head learned relative attention biases, making K/V
    reusable when the context window slides during autoregressive rollout.
    """

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        self.depth = depth
        self.heads = heads
        self.dim_head = dim_head
        self.mlp_dim = mlp_dim
        self.emb_dropout = emb_dropout
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
            max_context=num_frames,
        )

    def configure_quantization(
        self,
        experiment_a=False,
        experiment_b=False,
        experiment_c=False,
        bits=8,
        scale_mode='fixed',
    ):
        self.transformer.configure_quantization(
            experiment_a,
            experiment_b,
            experiment_c,
            bits,
            scale_mode,
        )

    def forward(self, x, c):
        """Ordinary full-context path used for training.

        x: (B, T, d)
        c: (B, T, act_dim)
        """
        if x.size(1) > self.num_frames:
            raise ValueError(
                f'Predictor received {x.size(1)} tokens, but '
                f'num_frames={self.num_frames}'
            )
        x = self.dropout(x)
        return self.transformer(x, c)

    def prefill(self, x, c):
        """Run the initial context and initialize all layer K/V caches."""
        if x.size(1) > self.num_frames:
            raise ValueError(
                f'Prefill received {x.size(1)} tokens, but '
                f'num_frames={self.num_frames}'
            )
        x = self.dropout(x)
        return self.transformer.prefill(x, c)

    def decode(self, x, c, kv_caches):
        """Decode exactly one new latent token using the sliding KV cache."""
        if x.size(1) != 1 or c.size(1) != 1:
            raise ValueError(
                'Predictor.decode expects x and c with sequence length 1; '
                f'got x={tuple(x.shape)}, c={tuple(c.shape)}'
            )
        x = self.dropout(x)
        return self.transformer.decode(x, c, kv_caches)
