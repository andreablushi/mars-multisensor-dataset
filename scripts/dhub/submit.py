"""Registering a version of one stage on DigitalHub, and starting it."""

from __future__ import annotations

from collections.abc import Sequence

import digitalhub as dh
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from mars_multisensor_dataset.building.preprocessing.ctx import isis
from mars_multisensor_dataset.common.paths import REPO_ROOT

SWITCHES = ("dh", "force", "ref", "only_stats", "digitalhub")


def stage_config_overrides() -> list[str]:
    """Return the running script's overrides of its stage's own config file.

    Returns:
        overrides: Its Hydra overrides, bar its switches and `digitalhub` keys.
    """
    return [
        one
        for one in HydraConfig.get().overrides.task
        if one.split("=")[0].lstrip("+~").split(".")[0] not in SWITCHES
    ]


def submitted(
    stage: str,
    ref: str,
    platform: DictConfig,
    overrides: Sequence[str] = (),
    **parameters,
) -> int:
    """Register a version of one stage from a pushed commit, and run it.

    Args:
        stage: The stage to submit, as `digitalhub.yaml` names its resources.
        ref: The branch, tag, or commit the platform clones.
        platform: The composed `digitalhub` section, its overrides applied.
        overrides: Hydra overrides of the stage's own config file, handed to the job.
        **parameters: What the handler is called with on the platform.

    Returns:
        code: A process exit code, zero once the job is started.
    """
    asked = platform.resources[stage]
    # The job installs the repository's requirements itself, so no image is built
    function = dh.get_or_create_project(platform.project).new_function(
        name=stage.replace("_", "-"),
        kind="python",
        python_version=platform.python_version,
        base_image=platform.base_image,
        code_src=f"git+{platform.repository}#{ref}",
        handler="scripts.dhub.job:run_installed_stage",
        requirements=str(REPO_ROOT / "requirements.txt"),
    )

    # Start the job, told where the clone lands and what the box holds
    root = platform.source_root
    run = function.run(
        action="job",
        profile=asked.profile + ("-shared" if asked.get("shared") else ""),
        resources={"cpu": str(asked.cpu), "mem": asked.memory, "disk": asked.disk},
        secrets=["DHCORE_PERSONAL_ACCESS_TOKEN"],
        envs=[
            {"name": "PYTHONPATH", "value": f"{root}:{root}/src:{root}/scripts"},
            *(isis.ENVS if asked.get("isis") else []),
        ],
        parameters={
            "stage": stage,
            "arguments": parameters
            | {"workers": asked.cpu}
            | ({"overrides": list(overrides)} if overrides else {}),
            "requirements": function.spec.requirements,
        },
        wait=False,
    )
    print(run.key)
    return 0
