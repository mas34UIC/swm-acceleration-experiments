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
