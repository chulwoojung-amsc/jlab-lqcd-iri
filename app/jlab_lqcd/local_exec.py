"""Local (no-scheduler) compute backend for the JLab LQCD IRI adapter.

A drop-in replacement for ``slurm`` on a single machine that has no Slurm
(e.g. a workstation). It exposes exactly the functions ``compute.py``,
``account.py`` and ``jlab_lqcd_impl.py`` call on the ``slurm`` module, but runs
each job as a background subprocess instead of submitting to a scheduler, and
reports a single synthetic project/allocation and an always-up cluster.

Selected via ``IRI_COMPUTE_BACKEND=local`` (see ``backend.py``). State is kept
in-memory for the life of the process; there is no persistence or multi-user
isolation — intended for local development and testing of the agent -> IRI ->
execution loop, not production.

Env:
  LOCAL_EXEC_DIR   base dir for generated scripts and logs (default: ~/.iri_local_jobs)
  LOCAL_PROJECT    synthetic project name (default: "local")
  LOCAL_USERS      comma-separated usernames in the project (default: current OS user)
"""

import asyncio
import datetime
import getpass
import os
import shlex
import uuid
from pathlib import Path

from ..routers.compute import models as compute_models
from ..routers.status import models as status_models
from ..routers.account import models as account_models
from ..types.scalars import AllocationUnit
from .models import SlurmProject
from ..apilogger import get_stream_logger
from ..config import LOG_LEVEL

logger = get_stream_logger(__name__, LOG_LEVEL)

LOCAL_EXEC_DIR = Path(os.environ.get("LOCAL_EXEC_DIR", Path.home() / ".iri_local_jobs"))
LOCAL_PROJECT = os.environ.get("LOCAL_PROJECT", "local")


def _local_users() -> list[str]:
    env = os.environ.get("LOCAL_USERS", "").strip()
    if env:
        return [u.strip() for u in env.split(",") if u.strip()]
    try:
        return [getpass.getuser()]
    except Exception:
        return ["local"]


def _now() -> float:
    return datetime.datetime.now(datetime.timezone.utc).timestamp()


class _LocalJob:
    """In-memory record of one locally executed job."""

    def __init__(self, job_id: str, job_spec: compute_models.JobSpec, user: str, account: str | None):
        self.id = job_id
        self.job_spec = job_spec
        self.user = user
        self.account = account
        self.state = compute_models.JobState.QUEUED
        self.start = _now()
        self.exit_code: int | None = None
        self.message: str | None = "Submitted to local executor"
        self.proc: asyncio.subprocess.Process | None = None


# job_id -> _LocalJob
_JOBS: dict[str, _LocalJob] = {}


def _job_spec_to_script(job_spec: compute_models.JobSpec) -> str:
    """Build a plain bash script from a JobSpec (no #SBATCH directives).

    Mirrors the command assembly in sbatch_utils.job_spec_to_sbatch (env, pre/post
    launch, launcher + executable + arguments) but runs directly."""
    lines = ["#!/bin/bash", "set -e"]

    if job_spec.directory:
        lines.append(f"cd {shlex.quote(job_spec.directory)}")

    if job_spec.environment:
        for k, v in job_spec.environment.items():
            lines.append(f"export {k}={shlex.quote(v)}")

    if job_spec.pre_launch:
        lines.append(job_spec.pre_launch)

    cmd_parts: list[str] = []
    if job_spec.executable:
        cmd_parts.append(job_spec.executable)
    if job_spec.arguments:
        cmd_parts.extend(job_spec.arguments)
    if job_spec.launcher:
        cmd_parts = [job_spec.launcher] + cmd_parts
    if cmd_parts:
        lines.append(shlex.join(cmd_parts))

    if job_spec.post_launch:
        lines.append(job_spec.post_launch)

    return "\n".join(lines) + "\n"


def _make_failed_job(msg: str) -> compute_models.Job:
    """Match slurm._make_failed_job."""
    return compute_models.Job(
        id="-1",
        status=compute_models.JobStatus(
            state=compute_models.JobState.FAILED,
            message=msg,
        ),
    )


def _status_of(job: _LocalJob, include_meta: bool = True) -> compute_models.JobStatus:
    return compute_models.JobStatus(
        state=job.state,
        time=job.start,
        message=job.message,
        exit_code=job.exit_code,
        meta_data={"account": job.account} if include_meta else None,
    )


async def _watch(job: _LocalJob):
    """Await process completion and set the terminal state."""
    assert job.proc is not None
    rc = await job.proc.wait()
    if job.state == compute_models.JobState.CANCELED:
        return
    job.exit_code = rc
    if rc == 0:
        job.state = compute_models.JobState.COMPLETED
        job.message = "Completed"
    else:
        job.state = compute_models.JobState.FAILED
        job.message = f"Exited with code {rc}"


async def submit_job(
    user: str, account: str | None, job_spec: compute_models.JobSpec
) -> compute_models.Job:
    """Run the job as a background subprocess; return immediately (like a queue)."""
    job_id = uuid.uuid4().hex
    run_dir = LOCAL_EXEC_DIR / job_id
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return _make_failed_job(f"Could not create local run dir {run_dir}: {e}")

    script_path = run_dir / "job.sh"
    script_path.write_text(_job_spec_to_script(job_spec))
    os.chmod(script_path, 0o755)

    out_path = job_spec.stdout_path or str(run_dir / "stdout.log")
    err_path = job_spec.stderr_path or str(run_dir / "stderr.log")

    # Run in the requested directory only if it actually exists; otherwise fall
    # back to this job's run dir. (The demo adapter defaults a missing directory
    # to /home/<user.name>, which uses the display name and often doesn't exist;
    # a client may also omit it. Don't fail the launch over cwd.)
    cwd = job_spec.directory if (job_spec.directory and os.path.isdir(job_spec.directory)) else str(run_dir)
    if job_spec.directory and cwd != job_spec.directory:
        logger.warning(f"local_exec: directory {job_spec.directory!r} not found; running in {cwd}")

    job = _LocalJob(job_id, job_spec, user, account)
    try:
        out_f = open(out_path, "w")
        err_f = open(err_path, "w")
        job.proc = await asyncio.create_subprocess_exec(
            "/bin/bash", str(script_path), stdout=out_f, stderr=err_f,
            cwd=cwd,
        )
    except Exception as e:
        job.state = compute_models.JobState.FAILED
        job.message = f"Failed to launch: {e}"
        _JOBS[job_id] = job
        return compute_models.Job(id=job_id, status=_status_of(job), job_spec=job_spec)

    job.state = compute_models.JobState.ACTIVE
    job.message = "Running locally"
    _JOBS[job_id] = job
    asyncio.create_task(_watch(job))
    logger.info("Local job %s launched (pid %s)", job_id, job.proc.pid)
    return compute_models.Job(id=job_id, status=_status_of(job), job_spec=job_spec)


async def update_job(
    user: str, account: str | None, job_spec: compute_models.JobSpec, job_id: str
) -> compute_models.Job:
    """A running local job cannot be re-specified; report current state."""
    job = _JOBS.get(job_id)
    if job is None:
        return _make_failed_job(f"Unknown local job {job_id}")
    return compute_models.Job(id=job.id, status=_status_of(job), job_spec=job.job_spec)


async def get_job_status(
    user: str, job_id: str, historical: bool = False, include_spec: bool = False
) -> tuple[compute_models.JobStatus, compute_models.JobSpec | None]:
    job = _JOBS.get(job_id)
    if job is None:
        raise ValueError(f"Unknown local job {job_id}")
    return _status_of(job), (job.job_spec if include_spec else None)


async def get_user_jobs(
    user: str,
    filters: dict[str, object] | None = None,
    historical: bool = False,
    include_spec: bool = False,
    offset: int = 0,
    limit: int = 100,
) -> list[compute_models.Job]:
    jobs = [
        compute_models.Job(
            id=j.id,
            status=_status_of(j),
            job_spec=(j.job_spec if include_spec else None),
        )
        for j in _JOBS.values()
        if j.user == user
    ]
    return jobs[offset : offset + limit]


async def cancel_job(job_id: str, user: str) -> tuple[bool, str]:
    job = _JOBS.get(job_id)
    if job is None:
        return False, f"Unknown local job {job_id}"
    if job.user != user:
        return False, "Not the job owner"
    if job.state in (compute_models.JobState.COMPLETED, compute_models.JobState.FAILED,
                     compute_models.JobState.CANCELED):
        return False, f"Job already {job.state.value}"
    job.state = compute_models.JobState.CANCELED
    job.message = "Canceled by user"
    if job.proc is not None and job.proc.returncode is None:
        try:
            job.proc.terminate()
        except ProcessLookupError:
            pass
    return True, "Canceled"


async def get_all_slurm_projects() -> list[SlurmProject]:
    """One synthetic project containing the local user(s)."""
    return [SlurmProject(name=LOCAL_PROJECT, users=_local_users())]


async def get_project_allocation(
    project_name: str,
) -> list[account_models.AllocationEntry]:
    """A single effectively-unlimited allocation entry (local machine has no accounting)."""
    return [
        account_models.AllocationEntry(
            allocation=1_000_000.0, usage=0.0, unit=AllocationUnit.node_hours
        )
    ]


async def get_cluster_status() -> status_models.Status:
    """The local machine is 'up' as long as this process is running."""
    return status_models.Status.up
