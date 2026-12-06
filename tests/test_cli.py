import io
from contextlib import redirect_stdout
import unittest

from alskit import __version__
from alskit.cli import main


class TestCLI(unittest.TestCase):
    def test_doctor_exits_zero(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["doctor"])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn(f"alskit v{__version__}", out)
        self.assertIn("numpy", out)


if __name__ == "__main__":
    unittest.main()
