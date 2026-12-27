"""Small offline snapshots and worker configurations. No accelerator queries at import."""


def tiny_model(folder, layer_types=('linear_attention', 'full_attention')):
    """Save an actual multimodal Transformers checkpoint, not a mocked CausalLM."""
    import torch
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Tokenizer

    pieces = ['<|endoftext|>', '<|im_start|>', '<|im_end|>'] + sorted(ByteLevel.alphabet())
    tok = Qwen3_5Tokenizer(vocab={p: i for i, p in enumerate(pieces)}, merges=[],
                           eos_token='<|im_end|>', pad_token='<|endoftext|>',
                           extra_special_tokens=['<|im_start|>'])
    tok.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + ':' }}"
        "{% if m.role == 'assistant' and loop.last %}{{ '<think></think>' }}{% endif %}"
        "{{ m.content + '<|im_end|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant:<think></think>' }}{% endif %}")
    tok.save_pretrained(folder)
    config = Qwen3_5Config(
        text_config=dict(vocab_size=320, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=len(layer_types), num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                         linear_num_key_heads=2, linear_num_value_heads=2,
                         layer_types=list(layer_types),
                         tie_word_embeddings=True, eos_token_id=0,
                         rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                              mrope_section=[1, 1, 0], partial_rotary_factor=.25)),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=1, num_heads=2,
                           out_hidden_size=32, num_position_embeddings=16),
        tie_word_embeddings=True)
    torch.manual_seed(31)
    model = Qwen3_5ForConditionalGeneration(config)
    model.save_pretrained(folder)
    return model.model.language_model.state_dict()


def ddp_trial_payload():
    from transformers import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                               num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                               head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                               linear_num_key_heads=2, linear_num_value_heads=2,
                               layer_types=['linear_attention', 'full_attention'],
                               tie_word_embeddings=True, eos_token_id=0,
                               rope_parameters=dict(rope_type='default', rope_theta=10000000,
                                                    mrope_section=[1, 1, 0], partial_rotary_factor=.25))
    return dict(mode='ddp', optimizer='adafactor', batch_size=1, max_length=16,
                model='fixture/tiny', architecture='dense', stage='cpt', tf32=False,
                mixed_precision='off', config=config.to_dict())
