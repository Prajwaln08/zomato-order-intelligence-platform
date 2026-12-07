"""Paste verification evidence into docs/verification_log.md: the API checks, a passing and a failing gate run
(with exit statuses) and, with --docker, the image build, container run and /health call.

Run from the repository root:  PYTHONPATH=. python scripts/partE_verify.py [--docker [--port 8000]]
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

from src.report import write_section

VLOG, IMAGE, NAME = "docs/verification_log.md", "zomato-oip:latest", "zomato-oip"
ENV = os.environ | {"PYTHONPATH": ".", "HF_HUB_OFFLINE": "1"}


def run(cmd: list, shown: str, expect: int, tail: int = 0) -> str:
    """Run a command, check its exit status and return it as a pasted block: command, output (last `tail` lines
    if set) and exit status."""
    p = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    out = [
        l
        for l in (p.stdout + (p.stderr if tail else "")).strip().splitlines()
        if not l.startswith("View build details")
    ]  # a dashboard link
    if p.returncode != expect:
        sys.exit(f"{shown} exited {p.returncode}, expected {expect}\n{p.stdout}\n{p.stderr}")
    print(f"{shown} -> exit {p.returncode}")
    return f"```\n$ {shown}\n" + "\n".join(out[-tail:] if tail else out) + f"\n$ echo $?\n{p.returncode}\n```"


def get(url: str, body: dict | None = None) -> str:
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--docker",
    action="store_true",
    help="also build and run the image and call /health (needs a running Docker engine)",
)
parser.add_argument("--port", type=int, default=8000, help="host port mapped to the container's port 8000")
args = parser.parse_args()
py = sys.executable
write_section(VLOG, "api_checks", run([py, "tests/api_checks.py"], "PYTHONPATH=. python tests/api_checks.py", 0))
write_section(
    VLOG, "gates_pass", run([py, "-m", "mlops.pipeline_gates"], "PYTHONPATH=. python -m mlops.pipeline_gates", 0)
)
write_section(
    VLOG,
    "gates_fail",
    "A copy of `data/train.csv` with `distance_km` set to its median in every row, made in memory "
    "(no file is written):\n\n"
    + run(
        [py, "-m", "mlops.pipeline_gates", "--constant-column", "distance_km"],
        "PYTHONPATH=. python -m mlops.pipeline_gates --constant-column distance_km",
        1,
    ),
)
if args.docker:
    build = run(["docker", "build", "-t", IMAGE, "."], f"docker build -t {IMAGE} .", 0, tail=4)
    size = subprocess.run(
        ["docker", "image", "ls", IMAGE, "--format", "{{.Size}}"], capture_output=True, text=True
    ).stdout.strip()
    host = f"localhost:{args.port}"
    start = run(
        ["docker", "run", "-d", "--rm", "--name", NAME, "-p", f"{args.port}:8000", IMAGE],
        f"docker run -d --rm --name {NAME} -p {args.port}:8000 {IMAGE}",
        0,
    )
    try:
        for _ in range(60):  # wait until Uvicorn has finished the start-up that loads the models
            try:
                health = get(f"http://{host}/health")
                break
            except OSError:
                time.sleep(1)
        else:
            sys.exit("the container did not answer /health within 60 s")
        ask = get(f"http://{host}/support/ask", {"question": "How long does a refund take?"})
    finally:
        subprocess.run(["docker", "stop", NAME], capture_output=True)
    print("/health ->", health)
    write_section(
        VLOG,
        "docker",
        "\n\n".join(
            [
                f"Build (last lines of the BuildKit output; image size {size}):",
                build,
                f"Run (Uvicorn listens on port 8000 inside the container, mapped here to host port {args.port}):",
                start,
                f"```\n$ curl -s {host}/health\n{health}\n```",
                "Not required inside the container, shown for completeness: the image holds the models and data but "
                "not the Chroma store "
                "(gitignored, built by `scripts/partD_build_index.py`) or the downloaded language models, so "
                "`/support/ask` returns the refusal "
                f"string with `refused` true, as the brief allows:\n\n```\n$ curl -s -X POST {host}/support/ask -H "
                "'Content-Type: application/json' "
                f'-d \'{{"question": "How long does a refund take?"}}\'\n{ask}\n$ docker stop {NAME}\n```',
            ]
        ),
    )
print(f"updated: {VLOG}")
