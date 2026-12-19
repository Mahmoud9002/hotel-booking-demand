import argparse
import importlib.util
import os
from pathlib import Path
import sys


def main():
    # On Apple Silicon the sklearn wheel may already contain the OpenMP runtime.
    if sys.platform == "darwin":
        omp = Path(importlib.util.find_spec("sklearn").origin).parent / ".dylibs"
        env = "DYLD_FALLBACK_LIBRARY_PATH"
        if (omp / "libomp.dylib").exists() and str(omp) not in os.environ.get(env, "").split(":"):
            os.environ[env] = str(omp) + ":" + os.environ.get(env, "/usr/local/lib:/usr/lib")
            os.execv(sys.executable, [sys.executable, "-m", "src.gui", *sys.argv[1:]])
    parser = argparse.ArgumentParser(description="City Hotel local booking analysis")
    parser.add_argument("action", choices=["prepare", "serve", "check", "refresh"], nargs="?", default="serve")
    parser.add_argument("--port", type=int, default=5082)
    args = parser.parse_args()
    if args.action in {"prepare", "refresh"}:
        from .models import prepare
        prepare(refresh=args.action == "refresh")
    elif args.action == "check":
        import unittest
        from .models import ADR_PATH, CANCEL_PATH, ROOT
        if not (ADR_PATH.is_file() and CANCEL_PATH.is_file()):
            parser.error("Run python -m src.gui prepare before verification.")
        tests = unittest.defaultTestLoader.discover(str(ROOT/"tests"), pattern="test_gui.py")
        if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
            raise SystemExit(1)
    else:
        from .web import create_app
        create_app().run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
