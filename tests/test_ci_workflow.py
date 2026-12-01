"""Regression checks for commands embedded in the GitHub Actions workflow."""

from pathlib import Path

CI_WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"
IMAGE_RESCAN_WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "image-rescan.yml"
PRODUCTION_COMPOSE = Path(__file__).parents[1] / "docker-compose.production.yml"
DOCKERFILE = Path(__file__).parents[1] / "Dockerfile"


def test_ci_workflow_has_no_literal_newline_escape_in_shell_commands() -> None:
    """A literal ``\\n`` is one shell token, not a YAML line continuation."""
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")

    assert "\\n" not in workflow


def test_ci_uses_uv_native_dependency_check() -> None:
    """A clean uv environment does not guarantee that ``python -m pip`` exists."""
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")

    assert "uv pip check" in workflow
    assert "python -m pip check" not in workflow


def test_workflows_pin_actions_and_container_tools_immutably() -> None:
    workflows = CI_WORKFLOW.read_text(encoding="utf-8") + IMAGE_RESCAN_WORKFLOW.read_text(
        encoding="utf-8"
    )

    assert ":latest" not in workflows
    assert "actions/checkout@v" not in workflows
    assert "actions/upload-artifact@v" not in workflows
    assert "astral-sh/setup-uv@v" not in workflows
    assert "docker/setup-buildx-action@v" not in workflows


def test_production_compose_allows_the_documented_staging_environment() -> None:
    """The shared production-like compose file must not relabel staging."""
    compose = PRODUCTION_COMPOSE.read_text(encoding="utf-8")

    assert "ENVIRONMENT: ${ENVIRONMENT:-production}" in compose
    assert "ENVIRONMENT: production" not in compose


def test_plain_docker_build_defaults_to_the_runtime_image() -> None:
    """The final Docker stage must not be the CI-only test image."""
    stages = [
        line.strip().lower()
        for line in DOCKERFILE.read_text(encoding="utf-8").splitlines()
        if line.strip().lower().startswith("from ")
    ]

    assert stages[-1] == "from runtime as final"
