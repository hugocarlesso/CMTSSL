import os
import warnings
import logging

logger = logging.getLogger(__name__)


def get_suggested_num_workers():
    max_num_worker_suggest = None
    cpuset_checked = False
    if hasattr(os, "sched_getaffinity"):
        try:
            max_num_worker_suggest = len(os.sched_getaffinity(0))
            cpuset_checked = True
        except Exception:
            pass

    if max_num_worker_suggest is None:
        cpu_count = os.cpu_count()
        if cpu_count is not None:
            max_num_worker_suggest = cpu_count

    if max_num_worker_suggest is None:
        warnings.warn("Unable to get suggested number of workers!")
    logger.info(
        f"Suggested number of workers: {max_num_worker_suggest} (cpuset_checked={cpuset_checked})"
    )
    return max_num_worker_suggest


if __name__ == "__main__":
    print(get_suggested_num_workers())
