"""Small, download-free Qwen3.5 check on a real TPU. No model fallback."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import full, train
from .architecture_config import architecture_settings


def probe(output, architecture, device, dtype, hardware):
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(42)
    cfg = Qwen3_5TextConfig(vocab_size=512, hidden_size=128, intermediate_size=256,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=32, linear_key_head_dim=32, linear_value_head_dim=32,
                            linear_num_key_heads=4, linear_num_value_heads=4,
                            layer_types=['linear_attention', 'full_attention'], tie_word_embeddings=True,
                            rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                                 mrope_section=[2, 1, 1], partial_rotary_factor=.25))
    with TemporaryDirectory(prefix='kai-tpu-probe-') as tmp:
        folder = Path(tmp)
        Qwen3_5ForCausalLM(cfg).save_pretrained(folder)
        settings = architecture_settings(architecture, [0, 1] if architecture == 'loop' else None)
        args = SimpleNamespace(model=str(folder), revision=None, device='tpu', architecture_config=settings,
                               init_full=None, resume=None, loop_init='damped' if architecture == 'loop' else None)
        model = full.create(args, dtype, device, hardware)
        keys = ['model.embed_tokens.weight', 'model.layers.0.linear_attn.out_proj.weight',
                'model.layers.1.self_attn.q_proj.weight', 'model.layers.1.mlp.down_proj.weight']
        before = {k: full.weights(model)[k].detach().clone() for k in keys}
        opt = full.optimizer(model, full.LR['sft'])
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        batch = [train.Example([20, 26, 33], [42, 51, 63])]
        loss, norm = train.update(model, opt, scaler, batch, 1, 0, device)
        if not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0:
            raise RuntimeError('Probe failed: invalid backward or optimizer update')
        sig = {'method': 'full', **full.signature(args)}
        train.checkpoint(folder/'probe.pt', sig, 1, model, opt, scaler)
        state = torch.load(folder/'probe.pt', map_location='cpu', weights_only=True)
        if any(torch.equal(state['full'][k], before[k]) for k in keys):
            raise RuntimeError('Probe failed: no update in a representative full-weight matrix')
        if not all(v.device.type == 'cpu' and v.dtype == torch.float32 for v in state['full'].values()):
            raise RuntimeError('Probe failed: checkpoint did not contain portable FP32 master weights')
        save_bytes = (folder/'probe.pt').stat().st_size
    result = dict(synthetic=True, device=str(device), architecture=architecture, update_steps=1,
                  layers=['linear_attention','full_attention'], finite_loss=loss, grad_norm=norm,
                  verified_changed_weights=keys, checkpoint_bytes=save_bytes, hardware=hardware)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture', choices=['dense','loop'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device, dtype, hardware = train.configure_device('tpu')
    if device.type != 'tpu':
        raise RuntimeError('Hardware probe requires a native TPU; refusing any other device')
    probe(args.output, args.architecture, device, dtype, hardware)


if __name__ == '__main__':
    main()

