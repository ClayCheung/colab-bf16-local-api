"""GPU selection and notebook error handling without spending Colab units."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpu_profile import select_profile
from load_bf16 import check_gpu
import gguf_runtime
from vm import main


ROOT = Path(__file__).resolve().parents[1]


class GPUPathTests(unittest.TestCase):
    def test_precision_requires_capability_and_enough_free_memory(self):
        self.assertEqual(select_profile("auto", False, (7, 5), 14.5), "Q4_K_M")
        for legacy, quant in [("int4", "Q4_K_M"), ("int8", "Q8_0")]:
            self.assertEqual(select_profile(legacy, False, (7, 5), 14.5), quant)
            with self.assertRaisesRegex(RuntimeError, "pre-quantized"):
                check_gpu(legacy, False, (7, 5), 14.5)
        for quant in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
            self.assertEqual(select_profile(quant.lower(), False, (7, 5), 14.5), quant)
        with self.assertRaisesRegex(RuntimeError, "GiB free"):
            select_profile("Q8_0", False, (7, 5), 9)
        with self.assertRaisesRegex(RuntimeError, "Native BF16"):
            check_gpu("bf16", False, (7, 5), 14.5)
        for capability, free in [((8, 9), 22), ((8, 0), 39), ((9, 0), 79), ((12, 0), 94)]:
            self.assertEqual(select_profile("auto", True, capability, free), "bf16")
            check_gpu("bf16", True, capability, free)
        with self.assertRaisesRegex(RuntimeError, "GiB free"):
            check_gpu("bf16", True, (8, 9), 18)
        with self.assertRaisesRegex(ValueError, "MODEL_PRECISION"):
            check_gpu("Q4_K_M", False, (7, 5), 14.5)

    def test_gguf_download_requests_only_the_selected_file(self):
        import hashlib
        from types import SimpleNamespace
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "selected.gguf")
            p.write_bytes(b"GGUF-test-fixture")
            download = Mock(return_value=str(p))
            for profile in gguf_runtime.GGUF_HASHES:
                expected = gguf_runtime.MODEL_ID.split("/")[1] + "." + profile + ".gguf"
                with patch.dict("sys.modules", huggingface_hub=SimpleNamespace(hf_hub_download=download)):
                    with self.assertRaisesRegex(RuntimeError, "SHA256"):
                        gguf_runtime.download_quant(profile)
                    digest = hashlib.sha256(p.read_bytes()).hexdigest()
                    with patch.dict(gguf_runtime.GGUF_HASHES, {profile: digest}):
                        self.assertEqual(gguf_runtime.download_quant(profile), p)
                    download.assert_called_with(repo_id=gguf_runtime.GGUF_REPO,
                                                revision=gguf_runtime.GGUF_REV, filename=expected)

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
    assert "--timeout" in sys.argv and "900" in sys.argv
    marker = re.search(r'print\("(COLAB_CELL_(select|load)_OK)"\)', code)
    assert marker
    if marker.group(2) == "select":
        assert "MODEL_PRECISION=auto" in sys.argv
        print("COLAB_SELECTED_PROFILE=Q4_K_M")
        print(marker.group(1))
    else:
        assert "MODEL_PRECISION=Q4_K_M" in sys.argv
        assert "hf_hub_download" in code and "snapshot_download" not in code and "from_pretrained" not in code
        if os.environ.get("COMPLETE"):
            print(marker.group(1))
        else:
            print("RuntimeError: simulated notebook failure", file=sys.stderr)
""")
            cli.chmod(0o700)
            env = dict(os.environ, D=d, S="mine", MODEL_PRECISION="auto", PATH=d+os.pathsep+os.environ["PATH"])
            run = subprocess.run([str(ROOT / "remote.sh"), "load"], env=env, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("did not complete", run.stderr)
            run = subprocess.run([str(ROOT / "remote.sh"), "load"], env={**env, "COMPLETE": "1"}, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(Path(d, "loaded-precision").read_text().strip(), "Q4_K_M")


if __name__ == "__main__":
    unittest.main()
