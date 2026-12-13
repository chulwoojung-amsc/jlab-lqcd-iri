"""Compute-backend selector.

Picks the module that provides the scheduler-facing functions
(submit_job, get_job_status, get_user_jobs, cancel_job, update_job,
_make_failed_job, get_all_slurm_projects, get_project_allocation,
get_cluster_status). Call sites do ``from . import backend as slurm`` so the
rest of the code is unchanged.

  IRI_COMPUTE_BACKEND=slurm   (default) real Slurm via slurm.py
  IRI_COMPUTE_BACKEND=local   background-subprocess executor via local_exec.py
                              (for machines with no scheduler)
"""

import os

_BACKEND = os.environ.get("IRI_COMPUTE_BACKEND", "slurm").strip().lower()

if _BACKEND == "local":
    from . import local_exec as _impl
else:
    from . import slurm as _impl

# Re-export the backend's public surface.
submit_job = _impl.submit_job
update_job = _impl.update_job
get_job_status = _impl.get_job_status
get_user_jobs = _impl.get_user_jobs
cancel_job = _impl.cancel_job
_make_failed_job = _impl._make_failed_job
get_all_slurm_projects = _impl.get_all_slurm_projects
get_project_allocation = _impl.get_project_allocation
get_cluster_status = _impl.get_cluster_status
