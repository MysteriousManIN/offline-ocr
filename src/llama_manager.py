"""Manages llama-server processes: start, health-check, and stop (Windows + Linux)."""
import atexit
import logging
import os
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx

from src.config import ModelSpec, Settings

log = logging.getLogger("llama")


class LlamaManager:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.procs: dict[str, subprocess.Popen] = {}
        self.lock = threading.RLock()
        self._mmproj_flag: str | None = None
        atexit.register(self.stop_all)

    def _projector_flag(self, binary: str) -> str:
        """Newer llama.cpp builds renamed --mmproj to --projector; detect from --help."""
        if self._mmproj_flag is None:
            self._mmproj_flag = "--mmproj"
            try:
                out = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=30)
                help_text = out.stdout + out.stderr
                if "--mmproj" not in help_text and "--projector" in help_text:
                    self._mmproj_flag = "--projector"
            except Exception:
                pass
        return self._mmproj_flag

    def healthy(self, spec: ModelSpec) -> bool:
        try:
            # Disable system proxy env vars so localhost health checks are not intercepted
            with httpx.Client(timeout=3, trust_env=False) as c:
                return c.get(f"{spec.url}/health").status_code == 200
        except httpx.HTTPError:
            return False

    def ensure(self, spec: ModelSpec) -> None:
        with self.lock:
            if self.s.model_swap and self.s.autostart:
                for other in [n for n in self.procs if n != spec.name]:
                    self.stop(other)
            if self.healthy(spec):
                return
            if not self.s.autostart:
                raise RuntimeError(f"{spec.name} server is not running at {spec.url} (LLAMA_AUTOSTART=false)")
            self._start(spec)

    def command(self, spec: ModelSpec) -> list[str]:
        binary = shutil.which(self.s.server_bin) or self.s.server_bin
        if not Path(binary).is_file():
            raise FileNotFoundError(f"llama-server not found: {self.s.server_bin} (check LLAMA_SERVER_BIN in .env)")
        for label, file in (("model", spec.model), ("mmproj", spec.mmproj)):
            if not file or not Path(file).is_file():
                raise FileNotFoundError(
                    f"{spec.name} {label} file not found: '{file}'. "
                    "Run 'python download_models.py' first."
                )
        cmd = [
            binary, "-m", spec.model, self._projector_flag(binary), spec.mmproj,
            "--host", "127.0.0.1", "--port", str(spec.port),
            "-c", str(spec.ctx), "-ngl", str(self.s.gpu_layers),
            "--parallel", "1", "--jinja",
        ]
        return cmd + shlex.split(spec.extra_args, posix=self.s.platform != "windows")

    def _start(self, spec: ModelSpec) -> None:
        self.stop(spec.name)
        cmd = self.command(spec)
        env = os.environ.copy()
        kwargs: dict = {}
        if self.s.platform == "windows":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
            bin_dir = str(Path(cmd[0]).resolve().parent)
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [bin_dir, env.get("LD_LIBRARY_PATH")]))
        log_file = self.s.data_dir / "logs" / f"llama-{spec.name}.log"
        log.info("Starting %s server on port %s", spec.name, spec.port)
        with open(log_file, "wb") as out:  # truncate: keep llama logs bounded per server run
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, **kwargs)
        self.procs[spec.name] = proc
        deadline = time.monotonic() + self.s.start_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"{spec.name} llama-server exited unexpectedly (code {proc.returncode}):\n{tail}")
            if self.healthy(spec):
                log.info("%s server ready", spec.name)
                return
            time.sleep(1)
        self.stop(spec.name)
        raise TimeoutError(f"{spec.name} server did not become ready within {self.s.start_timeout}s; see {log_file}")

    def stop(self, name: str) -> None:
        proc = self.procs.pop(name, None)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def stop_all(self) -> None:
        for name in list(self.procs):
            self.stop(name)
