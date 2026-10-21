from pathlib import Path
import torch

@torch.no_grad()
def fake_scalar_quant_symmetric(
        weights: torch.Tensor,
        bits: int,
        granularity: str = "per_output_channel", 
        ) -> torch.Tensor:
    '''
    Compute "fake" symmetric scalar quantization on input tensor.
    Returns reconstructed tensor in fp (i.e. fake).
    Used to approximate accuracy using different rates/granularities.
    '''

    # min/max quant values
    qmin = -2**(bits-1)
    qmax = 2**(bits-1) - 1

    # calc max val based on granularity
    match granularity:
        case "per_tensor":
            max_abs = weights.abs().max()
        
        case "per_output_channel":
            if weights.ndim != 2:
                raise ValueError(
                    "per_output_channel is configured for 2D weights"
                    )
            max_abs = weights.abs().amax(dim=1, keepdim=True)

        case _:
            raise ValueError(f"Unsupported granularity: {granularity}")
    
    # set scale, handle all 0 tensors by filling with ones
    scale = torch.where(max_abs > 0,
                        (2*max_abs) / (2**bits - 1),
                        torch.ones_like(max_abs)
                        )

    # quantize
    q = torch.clamp(input=(torch.round(weights / scale)),
                    min=qmin,
                    max=qmax
                    )
        
    # reconstruct
    weights_hat = scale * q

    return weights_hat


def should_quantize_partial(name: str, tensor: torch.Tensor) -> bool:
    """
    Quantize MAC-dominant weights in the LeWM predictor datapath.

    Included:
      - Predictor attention projection weights
      - Predictor FFN weights
      - Predictor AdaLN modulation weights
      - Action encoder Conv1d weight
      - Action encoder linear weights
      - pred_proj linear weights

    Excluded:
      - Encoder/projector weights
      - Biases
      - LayerNorm / BatchNorm affine parameters
      - Positional embeddings
      - Running statistics
    """

    if not tensor.is_floating_point():
        return False

    # Standard 2-D Linear weights
    linear_weight = (
        tensor.ndim == 2
        and name.endswith(".weight")
        and (
            # Predictor Transformer
            (
                name.startswith("predictor.transformer.layers.")
                and (
                    ".attn.to_qkv.weight" in name
                    or ".attn.to_out.0.weight" in name
                    or ".mlp.net.1.weight" in name
                    or ".mlp.net.4.weight" in name
                    or ".adaLN_modulation.1.weight" in name
                )
            )

            # Action encoder Linear layers
            or name == "action_encoder.embed.0.weight"
            or name == "action_encoder.embed.2.weight"

            # Predictor projection MLP
            or name == "pred_proj.net.0.weight"
            or name == "pred_proj.net.3.weight"
        )
    )

    # Special path for Conv1d weight:
    # action_encoder.patch_embed.weight has shape [10, 10, 1]
    conv_weight = (
        tensor.ndim == 3
        and name == "action_encoder.patch_embed.weight"
    )

    return linear_weight or conv_weight

def quantize_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    bits: int = 8,
    granularity: str = "per_output_channel",) -> None:

    input_path = Path(input_path)
    output_path = Path(output_path)

    state_dict = torch.load(
        input_path,
        map_location="cpu",
    )

    quantized_count = 0
    skipped_count = 0

    # for name, tensor in state_dict.items():
    #     print(name, tensor.shape)

    # return

    for name, tensor in state_dict.items():
        
        if not should_quantize_partial(name, tensor):
            if "encoder" not in name and "projector" not in name:
                skipped_count += 1
            continue

        original_dtype = tensor.dtype
        original = tensor.float()

        quantized = fake_scalar_quant_symmetric(
            original,
            bits=bits,
            granularity=granularity,
        )

        state_dict[name] = quantized.to(original_dtype)
        quantized_count += 1

        mse = torch.mean((original - quantized) ** 2).item()
        max_error = torch.max(torch.abs(original - quantized)).item()

        print(
            f"{name}: shape={tuple(tensor.shape)}, "
            f"MSE={mse:.6e}, max_error={max_error:.6e}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, output_path)

    print()
    print(f"Quantized tensors: {quantized_count}")
    print(f"Skipped tensors:   {skipped_count}")
    print(f"Saved checkpoint:   {output_path}")


granularity = "per_tensor"
bits = 8
input_path = Path("../storage/checkpoints/lewm_relative/weights_epoch_10.pt")#.expanduser()
output_path = Path(f"../storage/checkpoints/quantized/lewm_relative/quantized-{bits}b/weights-{granularity}-{bits}b.pt")#.expanduser()

quantize_checkpoint(input_path, output_path, bits, granularity)



# x = torch.rand(2,2,2).abs()
# print(x)
# print(x.shape)
# print(x.amax(dim=0, keepdim=True))

'''test error'''
# torch.manual_seed(0)
# weights = torch.rand(2,2)
# print(weights)
# weights_hat = fake_scalar_quant_symmetric(weights, 8)

# mse = torch.mean((weights - weights_hat) ** 2)
# max_error = torch.max(torch.abs(weights - weights_hat))

# print("MSE:", mse.item())
# print("Maximum error:", max_error.item())