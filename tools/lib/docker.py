# ===- docker.py ------------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import json
import logging
import os
import shlex
import subprocess as sp
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Self

from .result import Err, Ok, Result, safe
from .runner import Runner

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

PYTORCH_IMAGE: str = "qcom-ubuntu22-{pyver}-sdk-{sdk_version}-torch-dev-env"


@safe(exceptions=json.JSONDecodeError)
def _parse_json(text: str) -> Any:
    return json.loads(text)


@safe(exceptions=json.JSONDecodeError)
def _parse_json_lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line]


# ===------------------------------------------------------------------------===
# FUNCTIONS
# ===------------------------------------------------------------------------===


def resolve_docker_image(pyver: str, pytorch: str | Path | None = None) -> str:
    """Resolve the PyTorch dev image matching its pinned SDK and Docker versions."""
    pytorch_value = pytorch or os.environ.get("PYTORCH")
    if not pytorch_value:
        raise RuntimeError(
            "PyTorch path is required to resolve the default Docker image; "
            "pass pytorch or set PYTORCH."
        )
    pytorch = Path(pytorch_value)
    utility = pytorch / "scripts" / "utility.sh"
    if not utility.is_file():
        raise FileNotFoundError(f"PyTorch utility script not found: {utility}")
    version_script = (
        'source "$1" && sdk_version && docker_version && '
        'printf "%s\\n%s\\n" "$SDK_VERSION" "$DOCKER_VERSION"'
    )
    versions = sp.run(
        ["bash", "-c", version_script, "bash", str(utility)],
        capture_output=True,
        text=True,
        check=False,
    )
    if versions.returncode != 0:
        raise RuntimeError(
            f"Failed to read SDK_VERSION and DOCKER_VERSION from {utility}: "
            f"{versions.stderr.strip()}"
        )
    try:
        sdk_version, docker_version = versions.stdout.splitlines()
    except ValueError as exc:
        raise RuntimeError(
            f"Could not parse SDK_VERSION and DOCKER_VERSION from {utility}"
        ) from exc

    repo = PYTORCH_IMAGE.format(
        pyver=("py" + pyver.replace(".", "")), sdk_version=sdk_version
    )
    return f"{repo}:{docker_version}"


# ===------------------------------------------------------------------------===
# CLASSES
# ===------------------------------------------------------------------------===


class CommandBuilder(ABC):
    @abstractmethod
    def build(self) -> list[str]:
        raise NotImplementedError("Subclasses must implement")

    @abstractmethod
    def execute(self, dry_run: bool = False) -> Result[Any, Any]:
        raise NotImplementedError("Subclasses must implement")


class DockerInspect(CommandBuilder):
    _image: str

    def __init__(self, image: str) -> None:
        self._image = image

    def __str__(self) -> str:
        return shlex.join(self.build())

    def build(self) -> list[str]:
        return ["docker", "inspect", self._image]

    def execute(self, dry_run: bool = False) -> Result[dict, str]:
        if dry_run:
            return Ok({})

        process = sp.run(self.build(), capture_output=True, text=True, check=False)
        if process.returncode != 0:
            return Err(process.stderr)
        return _parse_json(process.stdout).map_err(str)


class DockerRun(CommandBuilder, Runner):
    _image: str
    _mounts: dict[Path, Path]
    _env: dict[str, str]
    _flags: list[str]
    _args: list[str]

    def __init__(self, image: str, flags: list[str] | None = None) -> None:
        self._image = image
        self._mounts = {}
        self._env = {}
        self._flags = flags or []
        self._args = []

    def add_flags(self, *flags: str) -> Self:
        self._flags.extend(flags)
        return self

    def env(self, key: str, value: str | Path, *, override: bool = True) -> Self:
        if isinstance(value, Path) and not any(
            value.resolve().is_relative_to(dst.resolve())
            for dst in self._mounts.values()
        ):
            log.warning(
                f"Environment variable {key!r} points to a Path not mounted as a volume: {value}"
            )
        if override or key not in self._env:
            self._env[key] = str(value)
        return self

    def env_nooverride(self, key: str, value: str | Path) -> Self:
        return self.env(key, value, override=False)

    def env_optional(self, key: str, value: Any, *, override: bool = True) -> Self:
        if value:
            self.env(key, str(value), override=override)
        return self

    def mount(
        self, src: str | Path, dst: str | Path | None = None, *, override: bool = True
    ) -> Self:
        if dst is None:
            dst = src
        src = Path(src)
        dst = Path(dst)
        if not src.exists():
            log.error(f"Mounting directory that does not exist: {src!s}")
        if not dst.is_absolute():
            log.error(f"Mount destination must be an absolute path: {dst!s}")
        if override or src not in self._mounts:
            self._mounts[src] = dst
        return self

    def device(self, device: str | Path) -> Self:
        if not Path(device).exists():
            log.error(f"Mapping device that does not exist: {device}")
        return self.add_flags("--device", str(device))

    def workdir(self, workdir: str | Path) -> Self:
        return self.add_flags("--workdir", str(workdir))

    def entrypoint(self, entrypoint: str) -> Self:
        return self.add_flags("--entrypoint", entrypoint)

    def args(self, *args: Any) -> Self:
        self._args.extend(args)
        return self

    def arg_optional(self, flag: str, value: Any) -> Self:
        if value:
            if isinstance(value, bool):
                self.args(flag)
            else:
                self.args(flag, value)
        return self

    def export(
        self, variables: dict[str, str | Path], *, override: bool = True
    ) -> Self:
        for key, value in variables.items():
            self.env(key, value, override=override)
        return self

    @property
    def command(self) -> list[str]:
        return [str(arg) for arg in self._args]

    @property
    def display_name(self) -> str:
        return f"Docker: {self._image}"

    def __str__(self) -> str:
        return shlex.join(self.build())

    def __call__(self, *args, **kwargs) -> Result[None, int]:
        return self.execute(*args, **kwargs)

    def build(self) -> list[str]:
        cmd = ["docker", "run"]
        for src, dst in self._mounts.items():
            cmd.extend(["--volume", f"{src}:{dst}"])
        for key, value in self._env.items():
            cmd.extend(["--env", f"{key}={value}"])
        cmd.extend(self._flags)
        cmd.append(self._image)
        cmd.extend(self._args)
        return [str(part) for part in cmd]

    def execute(self, *args: str, dry_run: bool = False) -> Result[None, int]:
        cmd = self.build()
        cmd.extend(args)

        if dry_run:
            return Ok(None)

        process = sp.run(cmd, check=False)
        if process.returncode != 0:
            return Err(process.returncode)
        return Ok(None)


class DockerImages(CommandBuilder):
    _repository: str | None = None

    def __str__(self) -> str:
        return shlex.join(self.build())

    def repository(self, repo: str) -> Self:
        self._repository = repo
        return self

    def build(self) -> list[str]:
        cmd = ["docker", "images", "--format", "json"]
        if self._repository is not None:
            cmd.append(self._repository)
        return cmd

    def execute(self, dry_run: bool = False) -> Result[list[dict], str]:
        if dry_run:
            return Ok([])

        process = sp.run(self.build(), capture_output=True, text=True, check=False)
        if process.returncode != 0:
            return Err(process.stderr)
        # docker images --format json emits one JSON object per line (NDJSON)
        return _parse_json_lines(process.stdout).map_err(str)


class Docker:
    @staticmethod
    def run(image: str, *, args: list[str] | None = None) -> DockerRun:
        return DockerRun(image, flags=args)

    @staticmethod
    def inspect(image: str) -> DockerInspect:
        return DockerInspect(image)

    @staticmethod
    def images() -> DockerImages:
        return DockerImages()
