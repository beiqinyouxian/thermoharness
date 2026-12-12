import sys
import unittest
from pathlib import Path

if __name__ == "__main__":
    package = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package.parent))
    suite = unittest.defaultTestLoader.discover(str(package/"tests"), pattern="test_*.py")
    sys.exit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
