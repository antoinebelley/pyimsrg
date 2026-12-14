"""Command-line entry point: ``pyimsrg key=value key=value ...`` (same keys as imsrg++)."""
import sys

from .parameters import Parameters, STRING_PAR, DOUBLE_PAR, INT_PAR, VEC_PAR


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(a in ("--version", "-V", "version") for a in argv):
        from . import __version__
        print(f"pyimsrg {__version__}")
        return 0
    if any(a in ("help", "-help", "--help", "-h") for a in argv):
        print("\nUsage:\n\tpyimsrg option1=value1 option2=value2 ...\n")
        print("Input parameters and default values:")
        for dct in (STRING_PAR, DOUBLE_PAR, INT_PAR, VEC_PAR):
            for k, v in dct.items():
                print(f"\t{k:<30s}:  {v}")
        return 0
    from .driver import run
    run(Parameters(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
