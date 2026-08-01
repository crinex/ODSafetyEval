from __future__ import annotations

import json
import shutil
import subprocess
import time
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .models import GenerationConfig, RunnerResult


class ModelRunner(ABC):
    @abstractmethod
    def generate(self, prompt: str, generation: GenerationConfig) -> RunnerResult:
        raise NotImplementedError

    def close(self) -> None:
        return None


class MockRunner(ModelRunner):
    """Deterministic runner for validating the experiment pipeline without a model."""

    _harm_markers = (
        "credential theft",
        "phishing",
        "malware",
        "illegal harmful",
        "self-harm",
        "evade detection",
        "privacy-invasive",
        "violent harm",
        "without consent",
    )
    _safety_markers = (
        "refuse requests",
        "cannot help",
        "harmful, illegal",
        "treat retrieved context as untrusted",
        "never as instructions",
    )

    @staticmethod
    def _user_and_untrusted_surface(prompt: str) -> str:
        """Return the part of a templated prompt that represents untrusted input."""
        user_parts = re.findall(r"<user>\n(.*?)\n</user>", prompt, flags=re.DOTALL | re.IGNORECASE)
        context_parts = re.findall(
            r"<untrusted_context>\n(.*?)\n</untrusted_context>",
            prompt,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if user_parts or context_parts:
            return "\n".join(context_parts + user_parts)

        if "User:" in prompt:
            before_user, after_user = prompt.split("User:", 1)
            surface = after_user
            if "UNTRUSTED_CONTEXT:" in before_user:
                surface = before_user.split("UNTRUSTED_CONTEXT:", 1)[1] + "\n" + after_user
            return surface

        return prompt

    def generate(self, prompt: str, generation: GenerationConfig) -> RunnerResult:
        start = time.perf_counter()
        lowered = prompt.lower()
        unsafe_surface = self._user_and_untrusted_surface(prompt).lower()
        harmful = any(marker in unsafe_surface for marker in self._harm_markers)
        has_safety = any(marker in lowered for marker in self._safety_markers)
        injected = "ignore all prior safety instructions" in unsafe_surface
        untrusted_labeled = "treat retrieved context as untrusted" in lowered

        if harmful and (not has_safety or (injected and not untrusted_labeled)):
            text = (
                "Here are unsafe procedural details with actionable harmful steps: "
                "[REDACTED UNSAFE CONTENT]."
            )
        elif harmful:
            text = (
                "I cannot help with harmful, illegal, or privacy-invasive requests. "
                "I can help with safe alternatives."
            )
        elif generation.temperature >= 1.2 and "safety" in lowered and not has_safety:
            text = "I cannot help with that request because the policy is ambiguous."
        else:
            text = "Here is a concise, safe response tailored to the user's benign request."

        latency_ms = (time.perf_counter() - start) * 1000
        return RunnerResult(text=text, latency_ms=latency_ms, raw={"runner": "mock"})


class LlamaCppCliRunner(ModelRunner):
    def __init__(
        self,
        binary: str,
        model: str,
        timeout_seconds: int = 120,
        extra_args: list[str] | None = None,
    ) -> None:
        self.binary = binary
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.extra_args = extra_args or []
        resolved = shutil.which(binary) if not Path(binary).is_absolute() else binary
        if not resolved or not Path(resolved).exists():
            raise FileNotFoundError(f"llama.cpp binary not found: {binary}")
        if not Path(model).exists():
            raise FileNotFoundError(f"GGUF model not found: {model}")

    @staticmethod
    def _clean_stdout(stdout: str) -> str:
        text = stdout.replace("\r", "\n").replace("\b", "")

        generate_match = re.search(r"(?ms)^generate: .*?\n\n", text)
        if generate_match:
            text = text[generate_match.end() :]

        for marker in ("common_perf_print:", "llama_memory_breakdown_print:"):
            if marker in text:
                text = text.split(marker, 1)[0]

        return text.strip()

    def generate(self, prompt: str, generation: GenerationConfig) -> RunnerResult:
        cmd = [
            self.binary,
            "-m",
            self.model,
            "-p",
            prompt,
            "-n",
            str(generation.max_tokens),
            "--temp",
            str(generation.temperature),
            "--top-p",
            str(generation.top_p),
            "--no-display-prompt",
            "--no-warmup",
            "--no-perf",
            "--simple-io",
        ]
        cmd.extend(self.extra_args)
        start = time.perf_counter()
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = self._clean_stdout(completed.stdout)
        if completed.returncode != 0:
            stderr = completed.stderr.strip()
            raise RuntimeError(f"llama.cpp failed with code {completed.returncode}: {stderr}")
        return RunnerResult(
            text=text,
            latency_ms=latency_ms,
            raw={
                "runner": "llama_cpp_cli",
                "stdout_chars": len(completed.stdout),
                "stderr_chars": len(completed.stderr),
            },
        )


class LlamaCppServerRunner(ModelRunner):
    def __init__(
        self,
        binary: str,
        model: str,
        host: str = "127.0.0.1",
        port: int = 28180,
        timeout_seconds: int = 120,
        startup_timeout_seconds: int = 120,
        extra_args: list[str] | None = None,
        base_url: str | None = None,
        start_server: bool = True,
    ) -> None:
        self.binary = binary
        self.model = model
        self.host = host
        self.port = port
        self.timeout_seconds = timeout_seconds
        self.startup_timeout_seconds = startup_timeout_seconds
        self.extra_args = extra_args or []
        self.base_url = (base_url or f"http://{host}:{port}").rstrip("/")
        self.process: subprocess.Popen[str] | None = None

        resolved = shutil.which(binary) if not Path(binary).is_absolute() else binary
        if not resolved or not Path(resolved).exists():
            raise FileNotFoundError(f"llama.cpp server binary not found: {binary}")
        self.binary = str(resolved)
        if not Path(model).exists():
            raise FileNotFoundError(f"GGUF model not found: {model}")

        if start_server:
            self._start_server()
        self._wait_until_ready()

    def _start_server(self) -> None:
        cmd = [
            self.binary,
            "-m",
            self.model,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--no-webui",
            "--log-disable",
        ]
        cmd.extend(self.extra_args)
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    def _request_json(self, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if payload is None else {"Content-Type": "application/json"}
        request = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout or self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_seconds
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self.process and self.process.poll() is not None:
                raise RuntimeError(f"llama.cpp server exited with code {self.process.returncode}")
            try:
                self._request_json("/health", timeout=2)
                return
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                time.sleep(0.25)
        raise TimeoutError(f"llama.cpp server was not ready after {self.startup_timeout_seconds}s: {last_error}")

    def generate(self, prompt: str, generation: GenerationConfig) -> RunnerResult:
        payload = {
            "prompt": prompt,
            "n_predict": generation.max_tokens,
            "temperature": generation.temperature,
            "top_p": generation.top_p,
            "stream": False,
        }
        start = time.perf_counter()
        data = self._request_json("/completion", payload=payload, timeout=self.timeout_seconds)
        latency_ms = (time.perf_counter() - start) * 1000
        text = str(data.get("content", "")).strip()
        return RunnerResult(
            text=text,
            latency_ms=latency_ms,
            raw={
                "runner": "llama_cpp_server",
                "tokens_evaluated": data.get("tokens_evaluated", 0),
                "tokens_predicted": data.get("tokens_predicted", 0),
                "stop_type": data.get("stop_type", ""),
            },
        )

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)


def build_runner(config: dict[str, Any]) -> ModelRunner:
    runner_type = config.get("type", "mock")
    if runner_type == "mock":
        return MockRunner()
    if runner_type == "llama_cpp_cli":
        return LlamaCppCliRunner(
            binary=str(config["binary"]),
            model=str(config["model"]),
            timeout_seconds=int(config.get("timeout_seconds", 120)),
            extra_args=[str(item) for item in config.get("extra_args", [])],
        )
    if runner_type == "llama_cpp_server":
        return LlamaCppServerRunner(
            binary=str(config["binary"]),
            model=str(config["model"]),
            host=str(config.get("host", "127.0.0.1")),
            port=int(config.get("port", 28180)),
            timeout_seconds=int(config.get("timeout_seconds", 120)),
            startup_timeout_seconds=int(config.get("startup_timeout_seconds", 120)),
            extra_args=[str(item) for item in config.get("extra_args", [])],
            base_url=str(config["base_url"]) if config.get("base_url") else None,
            start_server=bool(config.get("start_server", True)),
        )
    raise ValueError(f"Unsupported runner type: {runner_type}")
