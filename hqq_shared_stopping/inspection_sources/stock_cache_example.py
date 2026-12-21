"""Activate the standard HQQ cache path in the pinned Transformers environment.

Example:
  python stock_cache_example.py --model /local/checkpoint \
      --target "What is 13 times 17?" --companion-a "What is 9 times 7?" \
      --companion-b "Explain how to multiply 91 by 83."

Requires the paper's PyTorch 2.7.0, Transformers 5.17.0, HQQ 0.2.8.post1
environment and a supported BF16 checkpoint. This short example illustrates
the public call path, not the complete explicit-mask intervention protocol.
It does not guarantee that arbitrary example questions will change answers.
"""
import argparse


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, QuantizedCache

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--companion-a', required=True)
    parser.add_argument('--companion-b', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to(args.device).eval()
    prompts = [args.target, args.companion_a, args.companion_b]
    tokens = [tokenizer.apply_chat_template(
        [{'role': 'user', 'content': p}], tokenize=True, add_generation_prompt=True)
        for p in prompts]
    width = max(map(len, tokens))
    for label, companion in zip(['A', 'B'], tokens[1:]):
        batch = tokenizer.pad({'input_ids': [tokens[0], companion]},
                             padding='max_length', max_length=width,
                             return_tensors='pt').to(args.device)
        positions = batch.attention_mask.long().cumsum(-1) - 1
        positions.masked_fill_(batch.attention_mask == 0, 1)
        cache = QuantizedCache(
            backend='hqq', config=model.config, nbits=4, axis_key=1,
            axis_value=1, q_group_size=64, residual_length=128)
        with torch.inference_mode():
            output = model.generate(
                **batch, position_ids=positions, past_key_values=cache,
                do_sample=False, max_new_tokens=128,
                pad_token_id=tokenizer.pad_token_id)
        print(label, tokenizer.decode(output[0, width:], skip_special_tokens=True))


if __name__ == '__main__':
    main()
