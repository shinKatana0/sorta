"""Run the complete dependency-free Python B1 checks for this repository copy."""
import unittest

import check
import verify_contract

if __name__ == "__main__":
    check.main()
    suite = unittest.defaultTestLoader.loadTestsFromModule(verify_contract)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
