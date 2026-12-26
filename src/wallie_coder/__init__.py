# Block: Package entry point for the wallie-coder terminal command.
# pyproject.toml points the "wallie-coder" script straight to main().
# Raises SystemExit with run_cli()'s return code so the terminal knows if it failed.
from wallie_coder.harness import run_cli


def main() -> None:
    raise SystemExit(run_cli())
