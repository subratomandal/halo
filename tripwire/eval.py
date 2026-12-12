"""Halo's eval_env with the ``tripwire`` environment registered; takes eval_env's flags unchanged:
python tripwire/eval.py --env_type tripwire --dataset <repo>:test --context_fields files --base_url ... --model ..."""

import tripwire.environment  # noqa: F401 — registers "tripwire"
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
