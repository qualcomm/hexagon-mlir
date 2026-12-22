# ===- runner.py ------------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import os
import shlex
import subprocess as sp
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Self

from .result import Err, Ok, Result


class Runner(ABC):
    """Common fluent interface for configuring and executing a command runner."""

    @abstractmethod
    def build(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def execute(self, *args: str, dry_run: bool = False) -> Result[None, int]:
        raise NotImplementedError

    @property
    @abstractmethod
    def command(self) -> list[str]:
        """Command presented to the user (not backend invocation flags)."""
        raise NotImplementedError

    @property
    @abstractmethod
    def display_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def env(self, key: str, value: str | Path, *, override: bool = True) -> Self:
        raise NotImplementedError

    @abstractmethod
    def env_nooverride(self, key: str, value: str | Path) -> Self:
        raise NotImplementedError

    @abstractmethod
    def env_optional(self, key: str, value: Any, *, override: bool = True) -> Self:
        raise NotImplementedError

    @abstractmethod
    def workdir(self, workdir: str | Path) -> Self:
        raise NotImplementedError

    @abstractmethod
    def args(self, *args: Any) -> Self:
        raise NotImplementedError

    @abstractmethod
    def arg_optional(self, flag: str, value: Any) -> Self:
        raise NotImplementedError

    @abstractmethod
    def export(
        self, variables: dict[str, str | Path], *, override: bool = True
    ) -> Self:
        raise NotImplementedError

    def __str__(self) -> str:
        return shlex.join(self.build())

    def __call__(self, *args: str, **kwargs: Any) -> Result[None, int]:
        return self.execute(*args, **kwargs)


class LocalRunner(Runner):
    """Execute a command directly on the host, defaulting to an interactive shell."""

    @property
    def command(self) -> list[str]:
        return self.build()

    @property
    def display_name(self) -> str:
        return "Local process"

    def __init__(self) -> None:
        self._env: dict[str, str] = {}
        self._args: list[str] = []
        self._workdir: Path | None = None

    def env(self, key: str, value: str | Path, *, override: bool = True) -> Self:
        if override or key not in self._env:
            self._env[key] = str(value)
        return self

    def env_nooverride(self, key: str, value: str | Path) -> Self:
        return self.env(key, value, override=False)

    def env_optional(self, key: str, value: Any, *, override: bool = True) -> Self:
        if value:
            self.env(key, str(value), override=override)
        return self

    def workdir(self, workdir: str | Path) -> Self:
        self._workdir = Path(workdir)
        return self

    def args(self, *args: Any) -> Self:
        self._args.extend(str(arg) for arg in args)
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

    def build(self) -> list[str]:
        return self._args.copy() or ["bash"]

    def execute(self, *args: str, dry_run: bool = False) -> Result[None, int]:
        cmd = self.build()
        cmd.extend(str(arg) for arg in args)

        if dry_run:
            return Ok(None)

        environment = os.environ.copy()
        environment.update(self._env)
        process = sp.run(cmd, check=False, cwd=self._workdir, env=environment)
        if process.returncode != 0:
            return Err(process.returncode)
        return Ok(None)
