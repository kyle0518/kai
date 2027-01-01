"""Shared Qwen chat parallel parity fixtures, independent of pytest and CUDA discovery."""
import torch

from kai_model.architecture import apply_architecture
from kai_model import ple
from kai_model.hf_compat import cache_kw, output_cache
from training import qwen


def make_model(full, device='cpu', dtype=torch.float32):
    cfg, cls = qwen.text_classes('qwen3_5_text')
    config = cfg(vocab_size=65, hidden_size=32, intermediate_size=65,
                 num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                 linear_key_head_dim=8, linear_value_head_dim=8,
                 linear_num_key_heads=2, linear_num_value_heads=2,
                 num_hidden_layers=24 if full else 4,
                 layer_types=['linear_attention'] * 3 + ['full_attention'] if not full else
                             (['linear_attention'] * 3 + ['full_attention']) * 6,
                 tie_word_embeddings=True, eos_token_id=0, pad_token_id=0,
                 max_position_embeddings=32, attn_implementation='sdpa',
                 rope_parameters=dict(rope_type='default', rope_theta=10000,
                                      mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    torch.manual_seed(43)
    model = cls(config).eval()
    if full:
        apply_architecture(model, 'loop', loop_lora=True, loop_lora_rank=4,
                           gated_residual=True, esc=True, block_attnres=True,
                           s0=True, lastkv_chunk_size=4)
        index = dict(version=1, groups=[1, 3, 5], excluded=[0],
                     bigram=[(1 << 18) | 2], trigram=[(1 << 36) | (2 << 18) | 3])
        ple.attach(model, index)
        with torch.no_grad():
            # Test trained, nonzero effects, not just identity initialization.
            for name, p in model.named_parameters():
                if 'kai_' in name or 'loop_gates' in name:
                    if p.numel() < 100_000:
                        p.normal_(std=.02)
            for gate in model.model.loop_gates:
                gate.bias.fill_(.5)
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    model.tie_weights()
    return model


def replay(model, device):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], device=device)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        whole = model(ids, attention_mask=mask, use_cache=False).logits.cpu()
        prefill = model(ids[:, :5], attention_mask=mask[:, :5], use_cache=True)
        # LastKV crosses a chunk boundary and PLE carries two-token context.
        one = model(ids[:, 5:6], attention_mask=mask[:, :6],
                    use_cache=True, **cache_kw(output_cache(prefill)))
        two = model(ids[:, 6:], attention_mask=mask, use_cache=True, **cache_kw(output_cache(one)))
        cached = torch.cat([prefill.logits, one.logits, two.logits], dim=1).cpu()
        # A fresh request must reproduce its first logits.
        again = model(ids[:, :5], attention_mask=mask[:, :5], use_cache=True).logits.cpu()
    return whole, cached, again
