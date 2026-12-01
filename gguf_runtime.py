"""Prepare and serve one pinned, already quantized GGUF in the selected Colab kernel."""

import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

MODEL_ID = "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"
GGUF_REPO = "mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF"
GGUF_REV = "a713868aa6cd2df2225dee8f77d1b8b07414d742"
GGUF_HASHES = {
    "Q4_K_M": "b4363b5710a29a03cab49bc10df92ca688f891eba1a63cae912e4d96f3fd7a65",
    "Q5_K_M": "8c2d1fe7840b2e684b00190cbe5223ee9cdc13dca0501bee5a50a04c73985ab0",
    "Q6_K": "a0abb45272377b819c80dcf666e32f5249e7afda1f22cd1bed930baa35a785da",
    "Q8_0": "75109e50a24e435e0670b5d8154f5507207d1566bff85ba58c6f02dcc2fdb840",
}
LLAMA_TAG = "b12900"
LLAMA_COMMIT = "441d0459869d534e94919e61c2193b4b7e8ef4a4"


def build_binary(work, capability):
    compiler = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(compiler).is_file() or not shutil.which("cmake") or not shutil.which("git"):
        raise RuntimeError("The Colab CUDA build requires nvcc, cmake and git. Check the connected GPU runtime.")
    source = work / LLAMA_TAG
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            checkout = Path(tmp) / "llama.cpp"
            subprocess.run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
                            "https://github.com/ggml-org/llama.cpp.git", str(checkout)], check=True)
            checkout.rename(source)
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if head != LLAMA_COMMIT:
        raise RuntimeError("llama.cpp checkout does not match the pinned revision.")
    arch = f"{capability[0]}{capability[1]}"
    build = work / f"build-{LLAMA_TAG}-sm{arch}"
    subprocess.run(["cmake", "-S", str(source), "-B", str(build), "-DGGML_CUDA=ON",
                    f"-DCMAKE_CUDA_COMPILER={compiler}", f"-DCMAKE_CUDA_ARCHITECTURES={arch}-real",
                    "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                    "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_OPENSSL=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "llama-server", "--parallel", "2"], check=True)
    server = build / "bin" / "llama-server"
    if not cuda_device_available(server, os.environ):
        raise RuntimeError("llama-server did not expose CUDA0. Check the toolkit, driver and build output.")
    return server


def cuda_device_available(server, env):
    result = subprocess.run([str(server), "--list-devices"], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=env)
    print(result.stdout[-1500:], flush=True)
    return result.returncode == 0 and re.search(r"^\s*CUDA0:", result.stdout, re.M) is not None


def release_bundle(work, kind):
    archive_name, expected = {
        "server": (f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", "bf5c5e758a8e9ec9c492951c4e06243ce4346627dc485a4a7a735c468a8e017e"),
        "cuda": (f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", "30d6aa55a8a48f4ecea179b67471c7d040931035d2cd7ca76ff1b1c7de6a7902"),
    }[kind]
    destination = work / f"{LLAMA_TAG}-{kind}"
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            archive = Path(tmp) / archive_name
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{archive_name}"
            subprocess.run(["curl", "-fL", "--retry", "2", "-o", str(archive), url], check=True)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise RuntimeError(f"llama.cpp {kind} archive failed its SHA256 check.")
            unpacked = Path(tmp) / "unpacked"
            unpacked.mkdir()
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(unpacked)], check=True)
            unpacked.rename(destination)
    return destination


def prepare_binary(work, capability):
    if platform.machine() == "x86_64" and platform.system() == "Linux":
        try:
            bundle = release_bundle(work, "server")
            server = next(bundle.rglob("llama-server"))
            env = dict(os.environ)
            dirs = {str(lib.parent) for lib in bundle.rglob("*.so*")}
            for root in sys.path:
                if root.endswith("site-packages"):
                    dirs.update(str(path) for path in Path(root).glob("nvidia/*/lib"))
            env["LD_LIBRARY_PATH"] = ":".join(sorted(dirs) + [env.get("LD_LIBRARY_PATH", "")])
            if cuda_device_available(server, env):
                return server, env
            # The server and its CUDA libraries are separate official release artifacts.
            libs = release_bundle(work, "cuda")
            extra = sorted({str(lib.parent) for lib in libs.rglob("*.so*")})
            env["LD_LIBRARY_PATH"] = ":".join(extra + [env["LD_LIBRARY_PATH"]])
            if cuda_device_available(server, env):
                return server, env
        except (OSError, subprocess.CalledProcessError, StopIteration) as exc:
            print(f"Prebuilt CUDA server unavailable ({exc}); building the pinned source for this GPU.", flush=True)
    return build_binary(work, capability), dict(os.environ)


def download_quant(profile):
    from huggingface_hub import hf_hub_download

    filename = f"{MODEL_ID.split('/')[1]}.{profile}.gguf"
    file = Path(hf_hub_download(repo_id=GGUF_REPO, revision=GGUF_REV, filename=filename))
    with file.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != GGUF_HASHES[profile]:
        raise RuntimeError(f"Incorrect SHA256 for {filename}; inspect the cached file before retrying.")
    return file


def prepare_gguf(task, profile):
    import torch

    if "model" in globals() or (globals().get("gguf_process") is not None and gguf_process.poll() is None):
        raise RuntimeError("A model or a live GGUF API already occupies this kernel. Reuse its approved service.")
    if profile not in GGUF_HASHES or not re.fullmatch(r"[A-Za-z0-9_-]+", task):
        raise ValueError("Invalid GGUF profile or task alias.")
    work = Path("/content") / f"colab-gguf-{task}"
    work.mkdir(mode=0o700, exist_ok=True)
    # The only model download is a single, verified, text-only quantized file.
    try:
        import huggingface_hub
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub==1.16.1"], check=True)
    server, env = prepare_binary(work, torch.cuda.get_device_capability(0))
    file = download_quant(profile)
    print(f"Prepared {profile}: {file.name} · {file.stat().st_size:,} bytes · sha256 {GGUF_HASHES[profile]}")
    return task, profile, server, file, work, env


def _log_tail(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 16000))
        return stream.read().decode(errors="replace")


def stop_gguf_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)


def start_gguf(prepared, task, profile, key_file, port, context):
    if prepared[:2] != (task, profile):
        raise RuntimeError("The prepared GGUF belongs to a different task or precision. Check the private task directory.")
    _, _, server, file, work, env = prepared
    if ((globals().get("gguf_process") is not None and gguf_process.poll() is None)
            or (globals().get("bf16_api_thread") is not None and bf16_api_thread.is_alive())):
        raise RuntimeError("An API is already running. Reuse the authorized service.")
    # Prevent claiming an unrelated service already bound to the requested port.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    if not 1024 <= context <= 262144:
        raise ValueError("GGUF_CTX must be between 1024 and 262144 tokens.")
    key_file.chmod(0o600)
    key = key_file.read_text().strip()
    if not key:
        raise ValueError("Empty API key.")
    command = [str(server), "-m", str(file), "--alias", MODEL_ID, "--device", "CUDA0",
               "--gpu-layers", "all", "--fit", "off", "--ctx-size", str(context), "--parallel", "1",
               "-b", "256", "-ub", "128", "--host", "127.0.0.1", "--port", str(port), "--api-key-file", str(key_file),
               "--jinja", "--reasoning", "off", "--verbosity", "4",
               "--no-ui", "--offline"]
    http = build_opener(ProxyHandler({}))

    def request(path, body=None, timeout=15):
        req = Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body else None,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with http.open(req, timeout=timeout) as response:
            return json.load(response)

    with tempfile.NamedTemporaryFile(prefix="service-", suffix=".log", dir=work, delete=False) as log:
        logfile = Path(log.name)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(300):
            if process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {process.returncode}. Inspect {logfile}")
            try:
                if request("/health", timeout=2).get("status") == "ok":
                    break
            except (URLError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"llama-server did not become ready. Inspect {logfile}")
        logs = logfile.read_text(errors="replace")
        layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", logs)
        if not layers or int(layers[1]) == 0 or layers[1] != layers[2]:
            raise RuntimeError(f"Full GPU offload was not confirmed. Inspect {logfile}")
        if MODEL_ID not in [m["id"] for m in request("/v1/models")["data"]]:
            raise RuntimeError("llama-server did not publish the expected model alias.")
        def ask(prompt, n):
            return request("/v1/chat/completions", {"model": MODEL_ID, "temperature": 0, "max_tokens": n,
                           "messages": [{"role": "user", "content": prompt}]}, timeout=180)
        sample = ask("2+3=? Reply with only the digit.", 1)
        if not sample["choices"] or sample.get("usage", {}).get("completion_tokens") != 1:
            raise RuntimeError("The one-token GGUF smoke test failed.")
        answer = ask("中国的首都是哪座城市？只回答城市名。", 32)["choices"][0]["message"]["content"]
        if not answer or "北京" not in answer or "<|" in answer:
            raise RuntimeError(f"Chinese GGUF smoke test failed: {answer!r}")
        print(f"{profile} ready · {layers[1]}/{layers[2]} GPU layers · one token OK · {answer} · {logfile}")
        return process
    except BaseException as exc:
        stop_gguf_process(process)
        output = _log_tail(logfile)
        print(f"GGUF startup failed; inspect task-private log {logfile}.", flush=True)
        if (isinstance(exc, Exception) and f"{LLAMA_TAG}-server" in server.parts
                and re.search(r"unsupported.*ptx|unsupported toolchain|no kernel image|invalid device function", output, re.I)):
            import torch
            print("Retrying with a CUDA binary compiled for the exact GPU.", flush=True)
            native = build_binary(work, torch.cuda.get_device_capability(0))
            compiled = (task, profile, native, file, work, dict(os.environ))
            return start_gguf(compiled, task, profile, key_file, port, context)
        raise


if __name__ == "__main__":
    task = os.environ["COLAB_TASK_NAME"]
    profile = os.environ["MODEL_PRECISION"]
    if os.environ["GGUF_ACTION"] == "load":
        gguf_prepared = prepare_gguf(task, profile)
    else:
        key_file = Path(os.environ["COLAB_REMOTE_KEY_FILE"])
        port = os.environ.get("BF16_PORT", "8090")
        if "gguf_prepared" not in globals():
            raise RuntimeError("Run ./remote.sh load in this kernel first.")
        gguf_process = start_gguf(gguf_prepared, task, profile, key_file, int(port), int(os.environ["GGUF_CTX"]))
        bf16_api_owner = (str(key_file), port)
