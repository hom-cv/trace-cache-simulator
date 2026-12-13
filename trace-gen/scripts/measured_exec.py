"""Measure CPU/memory of a command's children inside a Linux tool container."""

import json
import time
from collect import podman

# A fresh wrapper per call keeps RUSAGE_CHILDREN isolated from other rollouts.
WRAPPER = r"""
import json, resource, subprocess, sys, time
start = time.perf_counter_ns()
p = subprocess.run(['bash','-o','pipefail','-c',sys.argv[1]], capture_output=True, text=True)
r = resource.getrusage(resource.RUSAGE_CHILDREN)
print(json.dumps({'result': {'stdout':p.stdout,'stderr':p.stderr,'exit_code':p.returncode},
 'resource_usage': {'command_wall_ms':(time.perf_counter_ns()-start)/1e6,
 'child_user_cpu_ms':r.ru_utime*1000, 'child_system_cpu_ms':r.ru_stime*1000,
 'max_child_rss_bytes':r.ru_maxrss*1024, 'input_blocks':r.ru_inblock,
 'output_blocks':r.ru_oublock,
 'scope':'Linux RUSAGE_CHILDREN; peak RSS is not aggregate concurrent memory; excludes Podman service/host'}}))
"""


def execute_measured(name, command, timeout_seconds=45):
    start_ns, timer = time.time_ns(), time.perf_counter_ns()
    p = podman(
        "exec",
        name,
        "timeout",
        "--signal=TERM",
        "--kill-after=5s",
        str(timeout_seconds) + "s",
        "python3",
        "-c",
        WRAPPER,
        command,
        check=False,
        timeout=timeout_seconds + 15,
    )
    end_ns, elapsed = time.time_ns(), (time.perf_counter_ns() - timer) / 1e6
    if p.returncode == 0:
        payload = json.loads(p.stdout)
        return dict(
            start_ns=start_ns,
            end_ns=end_ns,
            execution_ms=elapsed,
            **payload,
            measurement_status="measured",
        )
    # A killed wrapper cannot report child resource counters. Never invent zeros.
    return dict(
        start_ns=start_ns,
        end_ns=end_ns,
        execution_ms=elapsed,
        result=dict(stdout=p.stdout, stderr=p.stderr, exit_code=p.returncode),
        resource_usage=None,
        measurement_status="wrapper_failed_or_timed_out",
    )
