"""Running code in Docker sandboxes (via ``llm_sandbox``).

- ``run_python_code``: for a Python snippet, optionally with pip packages, a custom image/Dockerfile, or input files
- ``execute_in_default_image``: for a single file in a language llm-sandbox supports natively (``SupportedLanguage``)
- ``execute_in_custom_image``: for everything else, e.g. a language llm-sandbox doesn't support, another image,
  extra files next to the code.
"""

import atexit
import logging
import os
import sys
import tempfile
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

from docker.errors import DockerException
from docker.models.containers import Container
from llm_sandbox import SandboxSession
from llm_sandbox.const import DefaultImage, SupportedLanguage
from llm_sandbox.exceptions import SandboxTimeoutError
from llm_sandbox.pool import PoolConfig, create_pool_manager
from llm_sandbox.pool.base import ContainerPoolManager

logger = logging.getLogger(__name__)


_pools: dict[tuple[str | None, tuple[str, ...] | None], ContainerPoolManager] = {}
_pools_lock = threading.Lock()


# A ContainerPoolManager (from llm_sandbox) manages a pool of pre-warmed Docker containers
# ready to execute sandboxed code. Spinning up a new container on every code execution is slow
# and resource-intensive, so the pool keeps a configurable number of containers alive and idle
# between uses. Each pool is scoped to a specific (image/dockerfile, packages) combination,
# ensuring containers already have the right dependencies installed. The process-level singleton
# cache in _pools means a given configuration only pays the startup cost once for the lifetime
# of the process, and concurrent callers are protected by a lock.
def get_or_create_pool(
    image: str | None = None,
    dockerfile: str | None = None,
    packages: list[str] | None = None,
    lang: str = "python",
    min_pool_size: int = 1,
    max_pool_size: int = 1,
    max_container_uses: int = 100,
    runtime_configs: dict[str, str] | None = None,
) -> ContainerPoolManager:
    assert image or dockerfile, "Either image or dockerfile must be provided"
    key = (image or dockerfile, tuple(packages) if packages else None)
    with _pools_lock:
        if key not in _pools:
            pool = create_pool_manager(
                config=PoolConfig(
                    min_pool_size=min_pool_size, max_container_uses=max_container_uses, max_pool_size=max_pool_size
                ),
                lang=lang,
                image=image,
                dockerfile=dockerfile,
                keep_template=True,
                libraries=packages,
                # The containers' main process ignores the default stop signal, so every stop would take 10s.
                runtime_configs={"stop_signal": "SIGKILL", **(runtime_configs or {})},
            )
            _pools[key] = pool
        return _pools[key]


def close_pools() -> None:
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:
            logger.exception("Error closing sandbox container pool")


atexit.register(close_pools)


class DockerReturnedEmptyOutput(Exception):
    """Raised when the docker returns an empty output."""


class SandboxSetupError(Exception):
    """Raised when a container cannot be prepared for running the code."""


@contextmanager
def _pooled_session(pool: ContainerPoolManager, lang: str) -> Iterator[Any]:
    """A session on a pooled container, which is only reused if the code left nothing running in it.

    Otherwise the leftovers would take memory and CPU from whatever runs there next. They are certain after a
    timeout, which only ends the wait, but code that ends by itself can leave processes behind too.
    """
    session: Any = SandboxSession(pool=pool, lang=lang, encoding_errors="replace")
    with session:
        try:
            yield session
        finally:
            if not _is_idle(session._pooled_container.container):
                # The pool removes a container that is used up instead of handing it out again.
                session._pooled_container.use_count = sys.maxsize


def _is_idle(container: Container) -> bool:
    """Whether nothing is running in the container apart from what it started itself."""
    try:
        processes = container.top(ps_args="-eo pid,sid")["Processes"]
    except DockerException:
        return False
    # The container's own processes share one session. Every command run in it gets another one.
    return len({session_id for _, session_id in processes}) == 1


def run_python_code(
    code: str,
    image: str | None = None,
    dockerfile: str | None = None,
    input_files: list[tuple[str, str]] | None = None,
    timeout: int = 60,
    packages: list[str] | None = None,
    runtime_configs: dict[str, str] | None = None,
) -> str:
    """
    Run code in a sandboxed environment.
    :param code: The code to run.
    :param image: Docker image to use.
    :param dockerfile: Dockerfile to use.
    :param input_files: pairs of host and docker paths, host files will be copied to the docker.
    :param timeout: Timeout in seconds, 0 if no timeout.
    :param packages: List of python packages to install with pip.
    :return: The output of the code.
    """

    # Only one of image or dockerfile should be provided.
    # we fallback to the default python image if no dockerfile is provided.
    resolved_image = image or (DefaultImage.PYTHON if not dockerfile else None)
    pool = get_or_create_pool(
        resolved_image,
        packages=packages,
        dockerfile=dockerfile,
        runtime_configs=runtime_configs,
    )
    with _pooled_session(pool, "python") as session:
        for host_file, docker_file in input_files or []:
            session.copy_to_runtime(host_file, docker_file)

        output = session.run(code, timeout=timeout)
        out = (output.stderr + output.stdout).strip()
        if isinstance(out, bytes):
            out = out.decode("utf-8")

        if not out.strip():
            raise DockerReturnedEmptyOutput("Docker returned an empty output.")
        return out


def execute_in_default_image(
    full_code: str, sandbox_lang: str, timeout: int, runtime_configs: dict[str, str] | None = None
) -> tuple[bool, str]:
    """Run code with llm-sandbox's native session.run(), in llm-sandbox's default image for ``sandbox_lang``.

    runtime_configs is passed to the container pool (e.g. ``{"mem_limit": "1g"}``).
    """
    image = getattr(DefaultImage, sandbox_lang.upper())
    pool = get_or_create_pool(image=image, lang=sandbox_lang, runtime_configs=runtime_configs)
    with _pooled_session(pool, sandbox_lang) as session:
        result: Any = session.run(full_code, timeout=timeout)
    return result.success(), result.stdout + result.stderr


class CustomLangConfig(NamedTuple):
    image: str
    file_ext: str
    commands: list[str]


def execute_in_custom_image(
    full_code: str,
    cfg: CustomLangConfig,
    timeout: int,
    extra_host_files: dict[str, str] | None = None,
    runtime_configs: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """Copy code (and optional extra files) into a language-specific Docker image and run.

    We open a SandboxSession with a dummy lang (SupportedLanguage.PYTHON) so that
    llm-sandbox sets up the container plumbing, but we never call session.run().
    Instead we write the code to a local temp file, copy it into the container with
    copy_to_runtime, and drive each compile/run command with execute_command.

    Each invocation gets a unique UUID-named directory inside the container so that
    concurrent calls never clobber each other's source files or build artefacts.

    extra_host_files maps container filename -> host path for any additional files that
    should be copied into container_dir before the commands run (e.g. dependency jars).

    timeout applies to each command; one that exceeds it counts as failed.

    runtime_configs is passed to the container pool (e.g. ``{"mem_limit": "1g"}``).
    """
    run_id = uuid.uuid4().hex
    # copy_to_runtime uses arcname=os.path.basename(src), so the local filename
    # must match the desired in-container filename for put_archive to place it correctly.
    code_filename = f"code.{cfg.file_ext}"
    container_dir = f"/tmp/{run_id}"
    code_file = f"{container_dir}/{code_filename}"
    output = ""

    pool = get_or_create_pool(
        image=cfg.image,
        lang=SupportedLanguage.PYTHON,
        min_pool_size=1,
        max_pool_size=1,
        runtime_configs=runtime_configs,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, code_filename)
        with open(tmp_path, "w") as f:
            f.write(full_code)

        try:
            with _pooled_session(pool, SupportedLanguage.PYTHON) as session:
                mkdir = session.execute_command(f"mkdir -p {container_dir}")
                if not mkdir.success():
                    raise SandboxSetupError(
                        f"Could not create {container_dir} (exit code {mkdir.exit_code}): "
                        f"{mkdir.stderr or mkdir.stdout}"
                    )
                session.copy_to_runtime(tmp_path, code_file)
                for filename, host_path in (extra_host_files or {}).items():
                    session.copy_to_runtime(host_path, f"{container_dir}/{filename}")
                for cmd_template in cfg.commands:
                    cmd = cmd_template.format(code_file=code_file, container_dir=container_dir)
                    # Not `timeout` in the container: BusyBox's leaves the command's child processes running.
                    result = session.backend_session._execute_with_timeout(
                        session.execute_command, cmd, timeout=timeout if timeout > 0 else None
                    )
                    output = result.stdout + result.stderr
                    if not result.success():
                        break
        except SandboxTimeoutError as exc:
            return False, str(exc)

    return result.success(), output
