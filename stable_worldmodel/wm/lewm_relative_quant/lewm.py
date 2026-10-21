import torch
from einops import rearrange
from torch import nn


class LeWM(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        **kwargs,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.use_kv_cache = kwargs.pop('use_kv_cache', False)

        # Activation-quantization experiments.  All three switches are
        # independent and may be combined (A+B, A+C, A+B+C, ...).
        self.quant_experiment_a = kwargs.pop('quant_experiment_a', False)
        self.quant_experiment_b = kwargs.pop('quant_experiment_b', False)
        self.quant_experiment_c = kwargs.pop('quant_experiment_c', False)
        self.activation_quant_bits = kwargs.pop('activation_quant_bits', 8)
        self.activation_scale_mode = kwargs.pop(
            'activation_scale_mode', 'dynamic'
        )

        self.configure_activation_quantization(
            experiment_a=self.quant_experiment_a,
            experiment_b=self.quant_experiment_b,
            experiment_c=self.quant_experiment_c,
            bits=self.activation_quant_bits,
            scale_mode=self.activation_scale_mode,
        )

    def configure_activation_quantization(
        self,
        *,
        experiment_a=False,
        experiment_b=False,
        experiment_c=False,
        bits=8,
        scale_mode='dynamic',
    ):
        """Configure activation fake-quantization experiments.

        Experiment A
            Fake-quantize activation operands immediately before the
            MAC-dominant Conv/Linear operators in the action encoder,
            predictor, and pred_proj.  Normalization, nonlinearities, residual
            adds, QK/AV, and softmax remain floating point.

        Experiment B
            Fake-quantize K/V values when they are written to the sliding KV
            cache.  This only has an effect on the KV-cached rollout path.

        Experiment C
            Fake-quantize the Transformer residual stream after the attention
            residual and after the FFN residual in every predictor layer.

        ``scale_mode='dynamic'`` recomputes a per-tensor absmax scale at every
        quantizer invocation.  ``scale_mode='fixed'`` requires a calibration
        pass followed by ``end_activation_calibration()``.
        """
        if scale_mode not in {'dynamic', 'fixed'}:
            raise ValueError(
                f"scale_mode must be 'dynamic' or 'fixed', got {scale_mode!r}"
            )

        self.quant_experiment_a = experiment_a
        self.quant_experiment_b = experiment_b
        self.quant_experiment_c = experiment_c
        self.activation_quant_bits = bits
        self.activation_scale_mode = scale_mode

        if hasattr(self.action_encoder, 'configure_quantization'):
            self.action_encoder.configure_quantization(
                experiment_a, bits, scale_mode
            )
        elif experiment_a:
            raise TypeError(
                'action_encoder does not support activation quantization; '
                'use the modified module_relative.py.'
            )

        if hasattr(self.predictor, 'configure_quantization'):
            self.predictor.configure_quantization(
                experiment_a=experiment_a,
                experiment_b=experiment_b,
                experiment_c=experiment_c,
                bits=bits,
                scale_mode=scale_mode,
            )
        elif experiment_a or experiment_b or experiment_c:
            raise TypeError(
                'predictor does not support activation quantization; '
                'use the modified module_relative.py.'
            )

        # pred_proj belongs to the predictor accelerator datapath.  The encoder
        # projector is intentionally not configured/quantized here.
        if hasattr(self.pred_proj, 'configure_quantization'):
            self.pred_proj.configure_quantization(
                experiment_a, bits, scale_mode
            )
        elif experiment_a and not isinstance(self.pred_proj, nn.Identity):
            raise TypeError(
                'pred_proj does not support activation quantization; '
                'use the modified MLP implementation.'
            )

    def _activation_quantizers(self, enabled_only=True):
        """Yield (qualified_name, quantizer) pairs without importing its class."""
        for name, module in self.named_modules():
            if not getattr(module, '_is_fake_activation_quantizer', False):
                continue
            if enabled_only and not module.enabled:
                continue
            yield name, module

    @torch.no_grad()
    def begin_activation_calibration(self, reset=True):
        """Start collecting fixed-scale activation ranges.

        Quantizers return the original floating-point activations while this
        mode is active.  Run representative *inference rollouts* after calling
        this method.  If experiment B is enabled, those rollouts must use the
        KV-cache path so the K/V storage quantizers are actually exercised.
        """
        if self.activation_scale_mode != 'fixed':
            raise RuntimeError(
                'Calibration is only needed for scale_mode="fixed". '
                'Dynamic scaling computes a new scale on every inference call.'
            )

        count = 0
        for _, quantizer in self._activation_quantizers(enabled_only=True):
            quantizer.begin_calibration(reset=reset)
            count += 1
        if count == 0:
            raise RuntimeError('No activation quantizers are enabled.')
        return count

    @torch.no_grad()
    def end_activation_calibration(self):
        """Freeze all enabled fixed quantizers and return their statistics."""
        if self.activation_scale_mode != 'fixed':
            raise RuntimeError(
                'Calibration is only used with scale_mode="fixed".'
            )

        for _, quantizer in self._activation_quantizers(enabled_only=True):
            quantizer.freeze_calibration()
        return self.activation_quantization_summary()

    def activation_quantization_summary(self):
        """Return per-site scales and calibration statistics."""
        return {
            name: quantizer.stats()
            for name, quantizer in self._activation_quantizers(
                enabled_only=True
            )
        }

    def save_activation_calibration(self, path):
        """Save fixed activation scales separately from the model checkpoint."""
        state = {
            'version': 1,
            'bits': self.activation_quant_bits,
            'scale_mode': self.activation_scale_mode,
            'experiment_a': self.quant_experiment_a,
            'experiment_b': self.quant_experiment_b,
            'experiment_c': self.quant_experiment_c,
            'quantizers': {},
        }
        for name, quantizer in self._activation_quantizers(enabled_only=True):
            if quantizer.scale_mode == 'fixed' and not quantizer.calibrated:
                raise RuntimeError(
                    f'Cannot save: quantizer {name!r} is not calibrated.'
                )
            state['quantizers'][name] = quantizer.stats()
        torch.save(state, path)

    def load_activation_calibration(self, path, map_location='cpu'):
        """Load previously calibrated fixed scales into the enabled sites."""
        state = torch.load(path, map_location=map_location)
        if state.get('scale_mode') != 'fixed':
            raise ValueError('Calibration file does not contain fixed scales.')
        if int(state.get('bits')) != int(self.activation_quant_bits):
            raise ValueError(
                f"Calibration bits={state.get('bits')} do not match model "
                f'bits={self.activation_quant_bits}.'
            )

        current = dict(self._activation_quantizers(enabled_only=True))
        saved = state.get('quantizers', {})
        missing = [name for name in current if name not in saved]
        if missing:
            raise KeyError(
                'Calibration file is missing enabled quantizers: '
                + ', '.join(missing[:10])
                + (' ...' if len(missing) > 10 else '')
            )

        for name, quantizer in current.items():
            entry = saved[name]
            scale = entry.get('scale')
            if scale is None:
                raise ValueError(f'No frozen scale stored for {name!r}.')
            quantizer.load_fixed_scale(float(scale))

        return self.activation_quantization_summary()

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """
        pixels = info['pixels'].to(next(self.encoder.parameters()).dtype)
        b = pixels.size(0)
        pixels = rearrange(
            pixels, 'b t ... -> (b t) ...'
        )  # flatten for encoding
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info['emb'] = rearrange(emb, '(b t) d -> b t d', b=b)

        if 'action' in info:
            info['act_emb'] = self.action_encoder(info['action'])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, 'b t d -> (b t) d'))
        preds = rearrange(preds, '(b t) d -> b t d', b=emb.size(0))
        return preds

    def predict_prefill(self, emb, act_emb):
        """Predict from a full context and initialize the layer K/V caches."""
        preds, kv_caches = self.predictor.prefill(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, 'b t d -> (b t) d'))
        preds = rearrange(preds, '(b t) d -> b t d', b=emb.size(0))
        return preds, kv_caches

    def predict_decode(self, emb, act_emb, kv_caches):
        """Predict one new state using the layer-specific K/V caches."""
        preds, kv_caches = self.predictor.decode(emb, act_emb, kv_caches)
        preds = self.pred_proj(rearrange(preds, 'b t d -> (b t) d'))
        preds = rearrange(preds, '(b t) d -> b t d', b=emb.size(0))
        return preds, kv_caches

    ####################
    ## Inference only ##
    ####################

    def rollout(
        self,
        info,
        action_sequence,
        history_size: int = None,
        use_kv_cache: bool = True,
    ):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, H, C, h, w) — H context frames (block timesteps)
        action_sequence: (B, S, T, action_dim) — strictly-future candidates
        info['action_history']: (B, S, H - 1, action_dim) — executed action
            blocks between the context frames (required when H > 1)
         - S is the number of action plan samples
         - T is the planning horizon
        Returns ``info`` with ``predicted_emb`` of shape (B, S, H + T, D);
        the first H entries are the encoded context frames.
        """
        if history_size is None:
            history_size = getattr(self.predictor, 'num_frames', 3)
        if use_kv_cache is None:
            use_kv_cache = self.use_kv_cache
        if use_kv_cache and history_size != getattr(
            self.predictor, 'num_frames', history_size
        ):
            raise ValueError(
                'KV-cached rollout currently expects history_size to match '
                'predictor.num_frames.'
            )

        assert 'pixels' in info, 'pixels not in info_dict'
        H = info['pixels'].size(2)
        B, S, T = action_sequence.shape[:3]
        act_past = info.get('action_history')
        if act_past is None:
            act_past = action_sequence.new_zeros(
                B, S, 0, action_sequence.size(-1)
            )
        assert act_past.size(2) == H - 1, (
            f'action_history must hold H-1={H - 1} executed blocks, '
            f'got {act_past.size(2)}'
        )
        # action paired with context frame k is the block leaving it; the
        # current frame (k = H-1) pairs with the first candidate
        info['action'] = torch.cat(
            [act_past, action_sequence[:, :, :1]], dim=2
        )

        # encode initial state, or reuse cached embedding from a prior rollout.
        # detach: to avoid backprop in encoder
        if 'emb' not in info:
            _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
            _init = self.encode(_init)
            info['emb'] = (
                _init['emb'].detach().unsqueeze(1).expand(B, S, -1, -1)
            )

        # flatten batch and sample dimensions for rollout
        emb_init = rearrange(info['emb'], 'b s ... -> (b s) ...')
        act_past_flat = rearrange(act_past, 'b s ... -> (b s) ...')
        act_cand_flat = rearrange(action_sequence, 'b s ... -> (b s) ...')
        all_act_emb = self.action_encoder(
            torch.cat([act_past_flat, act_cand_flat], dim=1)
        )  # (BS, H - 1 + T, A_emb); index k = block leaving frame k

        # rollout predictor autoregressively, one step per candidate
        # emb_list holds individual (BS, D) frames, each with its own grad_fn
        HS = history_size
        emb_list = list(emb_init.unbind(dim=1))  # H tensors of shape (BS, D)

        if not use_kv_cache:
            # Original LeWM behavior: reconstruct and recompute the full
            # sliding context window at every autoregressive step.
            for t in range(T):
                lo = max(0, H + t - HS)
                emb_trunc = torch.stack(emb_list[lo:], dim=1)  # (BS, HS, D)
                act_trunc = all_act_emb[:, lo : H + t]  # (BS, HS, A_emb)
                emb_list.append(self.predict(emb_trunc, act_trunc)[:, -1])
        elif T > 0:
            # KV-cached path:
            #   1) prefill once on the initial context,
            #   2) retain the last HS-1 K/V entries in every layer,
            #   3) decode one newly predicted latent at a time.
            # Relative position is applied as an attention-logit bias, so a
            # cached K/V does not need to be recomputed as its window-relative
            # age changes.
            lo = max(0, H - HS)
            emb_prefill = torch.stack(emb_list[lo:], dim=1)
            act_prefill = all_act_emb[:, lo:H]
            pred, kv_caches = self.predict_prefill(
                emb_prefill, act_prefill
            )
            emb_list.append(pred[:, -1])

            for t in range(1, T):
                # The newly predicted state is now the only new Transformer
                # token.  Its conditioning action is the block leaving that
                # state: action index H+t-1 in all_act_emb.
                emb_new = emb_list[-1].unsqueeze(1)  # (BS, 1, D)
                act_new = all_act_emb[:, H + t - 1 : H + t]
                pred, kv_caches = self.predict_decode(
                    emb_new, act_new, kv_caches
                )
                emb_list.append(pred[:, -1])

        emb = torch.stack(emb_list, dim=1)  # (BS, H + T, D)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, '(b s) ... -> b s ...', b=B, s=S)
        info['predicted_emb'] = pred_rollout

        return info


__all__ = ['LeWM']