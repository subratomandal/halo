"""Halo's eval_env with the ``tripwire`` environment registered; takes eval_env's flags unchanged. Pass the training
recipe as ``--training_config`` so the eval runs the episode budget, sampling and environment the policy trained under:
python tripwire/eval.py --env_type tripwire --training_config <recipe.yaml> --dataset <repo> --context_fields files ..."""

import tripwire.environment  # noqa: F401 — registers "tripwire"
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
