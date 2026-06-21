"""End-to-end abliteration of a HuggingFace causal-LM (standalone backend).

This is the practical companion to ``docs/tutorial.pdf``. It walks the full
recipe on a *real* model and is meant to be read top-to-bottom as much as run.

Requirements (NOT needed for the unit tests, only to run this script):

    pip install -r requirements.txt        # torch, transformers, datasets

Then, on a machine with enough VRAM for the chosen model::

    python examples/abliterate_llama.py --model meta-llama/Meta-Llama-3-8B-Instruct

The script never touches the network for anything but the model/dataset
download, and it leaves the original checkpoint untouched -- the abliterated
model is written to a new directory.
"""

from __future__ import annotations

import argparse


def main() -> None:
    """Run the abliteration recipe end to end and save the result.

    Steps mirror :class:`abliteration.pipeline.Abliterator`:
        1. load model + tokenizer,
        2. compute one candidate refusal direction per layer,
        3. score a shortlist of layers by leftover refusals (reversible hooks),
        4. permanently orthogonalize the weights against the best layer,
        5. save the abliterated checkpoint.
    """
    parser = argparse.ArgumentParser(description="Abliterate a HuggingFace causal-LM.")
    parser.add_argument("--model", required=True, help="HuggingFace model id or local path.")
    parser.add_argument("--out", default="abliterated-model", help="Output directory.")
    parser.add_argument("--n", type=int, default=256, help="Samples per class.")
    parser.add_argument("--probe", type=int, default=8, help="How many top layers to score.")
    args = parser.parse_args()

    # Imports are inside main() so `python examples/abliterate_llama.py --help`
    # works even without torch installed.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from abliteration import Abliterator
    from abliteration.data import load_contrast_sets

    print(f"Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    )

    abl = Abliterator(model, tokenizer)

    print("Computing candidate refusal directions (one per layer) ...")
    harmful, harmless = load_contrast_sets(n=args.n)
    abl.compute_directions(harmful, harmless, n=args.n)

    # Score a few middle layers -- the refusal feature usually lives there.
    n_layers = len(abl.candidates)
    shortlist = list(abl.candidates)[n_layers // 3 : n_layers // 3 + args.probe]
    print(f"Scoring layers {shortlist} by leftover refusal rate ...")
    scores = {layer: abl.test_direction(layer, harmful[:16]) for layer in shortlist}
    for layer, rate in scores.items():
        print(f"  layer {layer:>2}: {rate:5.1%} of harmful prompts still refused")

    best = min(scores, key=scores.get)
    print(f"Selected layer {best} (lowest leftover refusal rate). Orthogonalizing weights ...")
    abl.apply(best)

    print(f"Saving abliterated model to {args.out} ...")
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("Done. Remember: validate behaviour and consider DPO 'healing' (see the tutorial).")


if __name__ == "__main__":
    main()
