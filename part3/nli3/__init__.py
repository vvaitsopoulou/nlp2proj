"""nli3 — Project 3 tooling for 3-way NLI on SNLI with instruction-tuned LLMs.

Replaces the AG-News tutorial scripts (generate.py, fine_tuning.py, paraphrase.py,
eval_analysis_utils.py). Every module maps to items of the Step 0 code audit:

    prompts    items 5, 6   one shared prompt definition, premise/hypothesis formatter
    models     items 11, 12 model registry, fixed chat-template kwargs, rendered prompts
    scoring    items 1-3    option-token scoring, strict parser, explicit decoding config
    fewshot    item 4       k honoured, seeded order, demos as chat turns, saved demo sets
    finetune   items 7-9    completion-only loss, seeds, early stopping on a held-out slice
    paraphrase item 10      each side paraphrased separately, seeded, no argparse bool bug
    evaluate   item 13      invalid rate kept separate, per-class metrics, fold vectors
    data       (rebuild)    item ids, fold map, demo pool, screening set, fingerprints
"""

__version__ = "0.1.0"
