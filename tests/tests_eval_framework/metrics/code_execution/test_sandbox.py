import os
import tempfile
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import docker
import llm_sandbox
import pytest
from docker.errors import NotFound
from llm_sandbox.data import ConsoleOutput

import eval_framework.metrics.completion.code_execution.sandbox as sandbox_module
from eval_framework.metrics.completion.code_execution.sandbox import (
    CustomLangConfig,
    SandboxSetupError,
    execute_in_custom_image,
    get_or_create_pool,
    run_python_code,
)

SHELL = CustomLangConfig(image="bash:5.2", file_ext="sh", commands=["bash {code_file}"])


class TestGetOrCreatePool:
    """Tests for get_or_create_pool caching behaviour."""

    @pytest.fixture(autouse=True)
    def reset_pools(self) -> Iterator[None]:
        """Isolate each test by clearing the module-level pool cache."""
        original = sandbox_module._pools.copy()
        sandbox_module._pools.clear()
        yield
        sandbox_module._pools.clear()
        sandbox_module._pools.update(original)

    def test_same_args_returns_cached_pool(self) -> None:
        # GIVEN create_pool_manager is mocked to return a fresh MagicMock each call
        target = "eval_framework.metrics.completion.code_execution.sandbox.create_pool_manager"
        with patch(target, side_effect=lambda **_: MagicMock()) as mock_create:
            # WHEN get_or_create_pool is called twice with identical arguments
            pool_first = get_or_create_pool(image="python:3.13-slim", packages=["numpy"])
            pool_second = get_or_create_pool(image="python:3.13-slim", packages=["numpy"])

            # THEN create_pool_manager is only invoked once and both calls yield the same object
            mock_create.assert_called_once()
            assert pool_first is pool_second

    def test_different_images_create_separate_pools(self) -> None:
        # GIVEN create_pool_manager is mocked
        target = "eval_framework.metrics.completion.code_execution.sandbox.create_pool_manager"
        with patch(target, side_effect=lambda **_: MagicMock()) as mock_create:
            # WHEN get_or_create_pool is called with two different images
            pool_a = get_or_create_pool(image="python:3.12-slim")
            pool_b = get_or_create_pool(image="python:3.13-slim")

            # THEN create_pool_manager is called once per unique image and returns distinct objects
            assert mock_create.call_count == 2
            assert pool_a is not pool_b

    def test_different_packages_create_separate_pools(self) -> None:
        # GIVEN create_pool_manager is mocked
        target = "eval_framework.metrics.completion.code_execution.sandbox.create_pool_manager"
        with patch(target, side_effect=lambda **_: MagicMock()) as mock_create:
            # WHEN get_or_create_pool is called with the same image but different package lists
            pool_a = get_or_create_pool(image="python:3.13-slim", packages=["numpy"])
            pool_b = get_or_create_pool(image="python:3.13-slim", packages=["pandas"])

            # THEN two distinct pools are created
            assert mock_create.call_count == 2
            assert pool_a is not pool_b

    def test_no_packages_and_empty_packages_are_same_key(self) -> None:
        # GIVEN create_pool_manager is mocked
        # packages=None and packages=[] are both falsy, so they share the same cache key
        target = "eval_framework.metrics.completion.code_execution.sandbox.create_pool_manager"
        with patch(target, side_effect=lambda **_: MagicMock()) as mock_create:
            pool_none = get_or_create_pool(image="python:3.13-slim", packages=None)
            pool_empty = get_or_create_pool(image="python:3.13-slim", packages=[])

            assert mock_create.call_count == 1
            assert pool_none is pool_empty

    def test_same_dockerfile_returns_cached_pool(self) -> None:
        # GIVEN create_pool_manager is mocked
        dockerfile = "FROM python:3.13-slim\nRUN pip install numpy"
        target = "eval_framework.metrics.completion.code_execution.sandbox.create_pool_manager"
        with patch(target, side_effect=lambda **_: MagicMock()) as mock_create:
            # WHEN get_or_create_pool is called twice with the same dockerfile
            pool_first = get_or_create_pool(dockerfile=dockerfile)
            pool_second = get_or_create_pool(dockerfile=dockerfile)

            # THEN the pool is only created once and the same object is returned
            mock_create.assert_called_once()
            assert pool_first is pool_second

    def test_different_dockerfiles_create_separate_pools(self) -> None:
        # GIVEN create_pool_manager is mocked
        dockerfile_a = "FROM python:3.12-slim"
        dockerfile_b = "FROM python:3.13-slim"
        target = "eval_framework.metrics.completion.code_execution.sandbox.create_pool_manager"
        with patch(target, side_effect=lambda **_: MagicMock()) as mock_create:
            # WHEN get_or_create_pool is called with two distinct dockerfiles
            pool_a = get_or_create_pool(dockerfile=dockerfile_a)
            pool_b = get_or_create_pool(dockerfile=dockerfile_b)

            # THEN a separate pool is created for each dockerfile
            assert mock_create.call_count == 2
            assert pool_a is not pool_b

    def test_dockerfile_with_packages_cached_separately(self) -> None:
        # GIVEN create_pool_manager is mocked
        dockerfile = "FROM python:3.13-slim"
        target = "eval_framework.metrics.completion.code_execution.sandbox.create_pool_manager"
        with patch(target, side_effect=lambda **_: MagicMock()) as mock_create:
            # WHEN called with the same dockerfile but different package lists
            pool_no_pkgs = get_or_create_pool(dockerfile=dockerfile)
            pool_with_pkgs = get_or_create_pool(dockerfile=dockerfile, packages=["numpy"])

            # THEN two distinct pools are created, one per (dockerfile, packages) combination
            assert mock_create.call_count == 2
            assert pool_no_pkgs is not pool_with_pkgs

            # AND a third call with the same dockerfile+packages reuses the cached pool
            pool_with_pkgs_again = get_or_create_pool(dockerfile=dockerfile, packages=["numpy"])
            assert mock_create.call_count == 2
            assert pool_with_pkgs_again is pool_with_pkgs


def test_run_python_code() -> None:
    # GIVEN a code which prints out a file
    with tempfile.TemporaryDirectory() as tmpdir:
        content = "hello!"
        filename = os.path.join(tmpdir, "o.txt")
        code = f"""with open("{filename}", "r") as f:\n""" """  print(f.read())\n"""
        with open(filename, "w") as f:
            f.write(content)
        # WHEN running it a docker with an injected file
        output = run_python_code(code, image="python:3.13-slim", input_files=[(str(filename), filename)])
        # THEN the code is executed and reads the correct content
        assert content == output


def test_run_python_code_timeout() -> None:
    code = """import time\ntime.sleep(15)"""

    with pytest.raises(llm_sandbox.exceptions.SandboxTimeoutError):
        run_python_code(code, image="python:3.13-slim", timeout=2)


def test_run_python_code_with_packages() -> None:
    output = run_python_code("import pytest", image="python:3.13-slim")
    assert "ModuleNotFoundError" in output
    output = run_python_code("import pytest\nprint(pytest.__name__)", image="python:3.13-slim", packages=["pytest"])
    assert "ModuleNotFoundError" not in output
    assert "pytest" in output


def test_container_is_reused_after_a_clean_run() -> None:
    # GIVEN a run that ended normally (a container's hostname is its id)
    _, first = execute_in_custom_image("hostname", SHELL, timeout=30)
    # WHEN running again
    _, second = execute_in_custom_image("hostname", SHELL, timeout=30)
    # THEN it runs in the same container
    assert first == second


def test_shell_timeout_does_not_leak_into_the_next_run() -> None:
    # GIVEN code that hangs in a command substitution, which outlives the shell that started it
    _, container_id = execute_in_custom_image("hostname", SHELL, timeout=30)
    success, output = execute_in_custom_image("x=$(while :; do :; done)", SHELL, timeout=2)
    assert not success
    assert "timed out" in output
    # WHEN running the next code
    success, next_container_id = execute_in_custom_image("hostname", SHELL, timeout=30)
    # THEN it gets a new container, and the old one is gone with everything that was running in it
    assert success
    assert next_container_id != container_id
    with pytest.raises(NotFound):
        docker.from_env().containers.get(container_id.strip())


def test_python_timeout_does_not_leak_into_the_next_run() -> None:
    # GIVEN code that hangs
    hostname = "import socket; print(socket.gethostname())"
    container_id = run_python_code(hostname, image="python:3.13-slim")
    with pytest.raises(llm_sandbox.exceptions.SandboxTimeoutError):
        run_python_code("while True: pass", image="python:3.13-slim", timeout=2)
    # WHEN running the next code
    next_container_id = run_python_code(hostname, image="python:3.13-slim")
    # THEN it gets a new container, and the old one is gone with everything that was running in it
    assert next_container_id != container_id
    with pytest.raises(NotFound):
        docker.from_env().containers.get(container_id)


def test_code_left_running_without_a_timeout_does_not_leak_into_the_next_run() -> None:
    # GIVEN code that ends normally but leaves a process running
    success, container_id = execute_in_custom_image("sleep 300 >/dev/null 2>&1 & hostname", SHELL, timeout=30)
    assert success
    # WHEN running the next code
    _, next_container_id = execute_in_custom_image("hostname", SHELL, timeout=30)
    # THEN it gets a new container
    assert next_container_id != container_id


def test_container_is_reused_when_its_main_process_starts_another_one() -> None:
    # GIVEN a container whose main process (jshell) starts a second one shortly after the container
    java = CustomLangConfig(image="ghcr.io/vndee/sandbox-java-11-bullseye", file_ext="sh", commands=["sh {code_file}"])
    _, container_id = execute_in_custom_image("sleep 4; hostname", java, timeout=30)
    # WHEN running the next code
    _, next_container_id = execute_in_custom_image("hostname", java, timeout=30)
    # THEN it runs in the same container
    assert next_container_id == container_id


def test_run_fails_with_the_reason_when_the_container_is_broken() -> None:
    # GIVEN a sandbox in which creating a directory fails
    session = MagicMock()
    session.__enter__.return_value = session
    session.__exit__.return_value = False
    session.execute_command.return_value = ConsoleOutput(exit_code=137, stderr="Killed")
    with (
        patch.object(sandbox_module, "get_or_create_pool"),
        patch.object(sandbox_module, "SandboxSession", return_value=session),
        # WHEN running code
        # THEN it fails with the reason
        pytest.raises(SandboxSetupError, match="137.*Killed"),
    ):
        execute_in_custom_image("echo ok", SHELL, timeout=30)
