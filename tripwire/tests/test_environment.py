"""Tripwire environment construction; needs the Halo image (torch).
python -m tripwire.tests.test_environment"""

from tripwire.environment import TripwireEnvironment


def test_unconfined_sandbox_is_refused():
    try:
        TripwireEnvironment(sandbox_backend="local")
    except ValueError as err:
        assert "allow_unisolated_sandbox" in str(err)
    else:
        raise AssertionError("an unconfined sandbox was accepted")


def test_unconfined_sandbox_runs_when_allowed():
    env = TripwireEnvironment(sandbox_backend="local", allow_unisolated_sandbox=True)
    assert not env.sandbox.isolated


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)  # noqa: T201 — CLI output
