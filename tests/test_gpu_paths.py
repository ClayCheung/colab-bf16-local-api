"""GPU selection and notebook error handling without spending Colab units."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from load_bf16 import check_gpu
from vm import main


ROOT = Path(__file__).resolve().parents[1]


class GPUPathTests(unittest.TestCase):
    def test_precision_requires_capability_and_enough_free_memory(self):
        for profile in ("int4", "int8"):
            check_gpu(profile, False, (7, 5), 14.5)
        with self.assertRaisesRegex(RuntimeError, "Native BF16"):
            check_gpu("bf16", False, (7, 5), 14.5)
        for capability, free in [((8, 9), 22), ((8, 0), 39), ((9, 0), 79), ((12, 0), 94)]:
            check_gpu("bf16", True, capability, free)
        with self.assertRaisesRegex(RuntimeError, "GiB free"):
            check_gpu("bf16", True, (8, 9), 18)
        with self.assertRaisesRegex(ValueError, "MODEL_PRECISION"):
            check_gpu("Q4_K_M", False, (7, 5), 14.5)

    def test_premium_requires_approval_before_calling_colab(self):
        for gpu in ("A100", "G4", "H100"):
            with self.subTest(gpu=gpu), patch("subprocess.run") as run:
                with self.assertRaisesRegex(SystemExit, "Ask the owner"):
                    main("new", gpu)
                run.assert_not_called()

    def test_received_hardware_mismatch_preserves_receipt_for_release(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, D=d, S="mine"):
            def allocate(argv):
                self.assertEqual(argv[-2:], ["--gpu", "T4"])
                Path(d, "sessions.json").write_text(json.dumps({"mine": {"accelerator": "L4", "endpoint": "target"}}))
                return subprocess.CompletedProcess(argv, 0)

            with patch("subprocess.check_output", side_effect=["Current balance: 8 compute units", "[other] other-vm | Hardware: L4"]), patch("subprocess.run", side_effect=allocate):
                with self.assertRaisesRegex(SystemExit, "vm.py release"):
                    main("new", "T4")
            receipt = json.loads(Path(d, "owned.json").read_text())
            self.assertEqual(receipt, {"name": "mine", "endpoint": "target"})
            self.assertEqual(Path(d, "allocation-attempt").read_text().strip(), "T4")

    def test_remote_requires_completed_notebook_cell(self):
        # Exercise the shell entrypoint against a fake CLI which always returns exit 0.
        with tempfile.TemporaryDirectory() as d:
            cli = Path(d, "colab")
            cli.write_text(r"""#!/usr/bin/env python3
import os,re,sys
if "exec" in sys.argv:
    code = sys.stdin.read()
    assert "MODEL_PRECISION=int4" in sys.argv and "--timeout" in sys.argv and "900" in sys.argv
    assert "from_pretrained" in code
    if os.environ.get("COMPLETE"):
        print(re.search(r'print\("(COLAB_CELL_load_OK)"\)', code).group(1))
    else:
        print("RuntimeError: simulated notebook failure", file=sys.stderr)
""")
            cli.chmod(0o700)
            env = dict(os.environ, D=d, S="mine", MODEL_PRECISION="int4", PATH=d+os.pathsep+os.environ["PATH"])
            run = subprocess.run([str(ROOT / "remote.sh"), "load"], env=env, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("did not complete", run.stderr)
            run = subprocess.run([str(ROOT / "remote.sh"), "load"], env={**env, "COMPLETE": "1"}, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
