import json
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

GENERATED_TOKENS = 40
PROMPTS = {
    "wolof-short": "Wax ma ci ñetti kàddu lan mooy Tabaski.",
    "french-short": "Explique en trois phrases ce qu'est le paludisme.",
    "long-past-sliding-window": "Résume ce texte en une phrase. " + "Le marché de Sandaga ouvre tôt le matin. " * 450,
}


def greedy_tokens(model, prompt_ids):
    tokens, first_logprobs = [], None
    for token, logprobs in generate_step(mx.array(prompt_ids), model, max_tokens=GENERATED_TOKENS):
        if first_logprobs is None:
            top = mx.argsort(-logprobs)[:5].tolist()
            first_logprobs = [[i, logprobs[i].item()] for i in top]
        tokens.append(int(token))
    return tokens, first_logprobs


def main(model_path: str, out_path: str) -> None:
    model, tokenizer = load(model_path)
    cases = []
    for name, text in PROMPTS.items():
        messages = [{"role": "user", "content": text}]
        prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        tokens, top5 = greedy_tokens(model, prompt_ids)
        cases.append({"name": name, "prompt_ids": prompt_ids, "expected": tokens, "top5_first_step": top5})
        print(f"{name}: {len(prompt_ids)} prompt tokens, {len(tokens)} generated")
    with open(out_path, "w") as out:
        json.dump(cases, out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
