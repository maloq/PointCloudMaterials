"""PhaseWM training CLI and checkpoint loader."""
from .simulate import load_model

__all__ = ["load_model", "main"]


def main(argv=None):
    from tools.liquid.v83_experiment import main as experiment_main

    return experiment_main(argv)


if __name__ == "__main__":
    main()
