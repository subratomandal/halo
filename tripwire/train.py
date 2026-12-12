"""Environmental GRPO with the ``tripwire`` environment registered:
torchrun --nproc_per_node=N tripwire/train.py examples/grpo/environmental/tripwire/<config>.yaml"""

import tripwire.environment  # noqa: F401 — registers "tripwire"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
