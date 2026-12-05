from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
import venv
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_SH = REPO_ROOT / "run.sh"


def _cuda_path_probe() -> str:
    source = RUN_SH.read_text(encoding="utf-8")
    match = re.search(
        r'WHISPER_CUDA_LIBRARY_PATH="\$\("\$\{PY\}" - <<\'PY\'\n(?P<probe>.*?)\nPY\n\)"',
        source,
        flags=re.DOTALL,
    )
    if match is None:
        raise AssertionError("Could not locate the CUDA library path probe in run.sh")
    return match.group("probe")


class RunShCudaLibraryPathTests(unittest.TestCase):
    def _run_probe(self, python_path: Path) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(python_path)
        return subprocess.run(
            [sys.executable, "-S", "-"],
            input=_cuda_path_probe(),
            text=True,
            capture_output=True,
            check=False,
            env=env,
        )

    def test_namespace_cuda_packages_do_not_require_module_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            cublas_lib = root / "nvidia" / "cublas" / "lib"
            cudnn_lib = root / "nvidia" / "cudnn" / "lib"
            cublas_lib.mkdir(parents=True)
            cudnn_lib.mkdir(parents=True)

            result = self._run_probe(root)

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                result.stdout.strip().split(":"),
                [str(cublas_lib.resolve()), str(cudnn_lib.resolve())],
            )

    def test_missing_cuda_packages_return_an_empty_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._run_probe(Path(temp_dir))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_parakeet_uses_cuda_onnxruntime_package(self) -> None:
        source = RUN_SH.read_text(encoding="utf-8")

        self.assertIn('"onnx-asr[hub]>=0.12.0"', source)
        self.assertIn('"onnxruntime-gpu[cuda,cudnn]<1.27"', source)
        self.assertIn('"CUDAExecutionProvider"', source)


class RunShRecorderONNXRuntimeTests(unittest.TestCase):
    @staticmethod
    def make_runtime_wheel(directory: Path, distribution: str, *, gpu: bool) -> None:
        version = "1.26.0"
        wheel_name = distribution.replace("-", "_")
        info = f"{wheel_name}-{version}.dist-info"
        files = {
            "onnxruntime/__init__.py": "from .capi import SessionOptions, get_available_providers\n",
            "onnxruntime/capi/__init__.py": (
                "class SessionOptions: pass\n"
                f"def get_available_providers(): return {['CUDAExecutionProvider', 'CPUExecutionProvider'] if gpu else ['CPUExecutionProvider']!r}\n"
            ),
            f"{info}/METADATA": (
                f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n"
                + ("Provides-Extra: cuda\nProvides-Extra: cudnn\n" if gpu else "")
            ),
            f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        if gpu:
            files["onnxruntime/capi/gpu_provider.fixture"] = "GPU-only library"
        record = f"{info}/RECORD"
        files[record] = "".join(f"{name},,\n" for name in [*files, record])
        with zipfile.ZipFile(directory / f"{wheel_name}-{version}-py3-none-any.whl", "w") as wheel:
            for name, content in files.items():
                wheel.writestr(name, content)

    def test_startup_repairs_overlapping_cpu_and_gpu_installations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            wheels = root / "wheels"
            wheels.mkdir()
            self.make_runtime_wheel(wheels, "onnxruntime-gpu", gpu=True)
            self.make_runtime_wheel(wheels, "onnxruntime", gpu=False)
            venv.create(root / "recorder", with_pip=True)
            python = root / "recorder/bin/python"
            env = {
                **os.environ,
                "PIP_CONFIG_FILE": os.devnull,
                "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                "PIP_NO_INDEX": "1",
                "PIP_FIND_LINKS": str(wheels),
                "PY": str(python),
                "PYTHONPATH": "",
            }

            def run(command: list[str]) -> subprocess.CompletedProcess[str]:
                return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

            def pip(*args: str) -> None:
                result = run([str(python), "-m", "pip", *args])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            # Reproduce the old startup. Pip keeps the GPU receipt and skips
            # reinstalling its files after the CPU wheel uninstalls them.
            pip("install", "onnxruntime-gpu")
            pip("install", "onnxruntime")
            pip("uninstall", "-y", "onnxruntime")
            pip("install", "onnxruntime-gpu[cuda,cudnn]<1.27")
            broken = run([str(python), "-c", "import onnxruntime; onnxruntime.SessionOptions()"])
            self.assertIn("has no attribute 'SessionOptions'", broken.stderr)

            source = RUN_SH.read_text(encoding="utf-8")
            start = source.index("check_recorder_onnxruntime() {")
            end = source.index("# Faster Whisper/CTranslate2", start)
            startup = ["bash", "-ec", source[start:end]]
            repaired = run(startup)
            self.assertEqual(repaired.returncode, 0, repaired.stdout + repaired.stderr)
            self.assertIn("Installing or repairing recorder ONNX Runtime", repaired.stdout)

            reused = run(startup)
            self.assertEqual(reused.returncode, 0, reused.stdout + reused.stderr)
            self.assertEqual(reused.stdout, "")


if __name__ == "__main__":
    unittest.main()
