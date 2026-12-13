"""Publish the instruction benchmark results as a single pull request comment."""

import json
import math
import os
import re
import subprocess
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

MARKER = "<!-- cpo3-instruction-counts -->"
PROBLEMS = {
    "sc50a": "SC50A",
    "lotfi": "LOTFI",
    "afiro": "AFIRO",
    "scfxm1": "SCFXM1",
    "primalc5": "PRIMALC5",
    "qafiro": "QAFIRO",
    "cvxqp1_s": "CVXQP1_S",
    "sambal": "sambal",
    "nql30": "nql30",
    "chainsing_1000_3": "chainsing-1000-3",
}
SOLVER_STATUSES = {
    "solved",
    "max_iterations",
    "primal_infeasible",
    "dual_infeasible",
    "time_limit",
    "numerical_error",
}


def valid_count(value: object, minimum: int) -> bool:
    return type(value) is int and minimum <= value < 2**53


def read_outcome(results: Path, revision: str, problem: str) -> tuple[str, str]:
    data = json.loads((results / revision / f"{problem}.json").read_text())
    iterations, status = data["iterations"], data["status"]
    if status == "solve_error" and iterations is None:
        return "—", status
    if status in SOLVER_STATUSES and valid_count(iterations, 0):
        return str(iterations), status
    raise ValueError(f"Invalid result for {problem} on {revision}")


def format_change(pct: float) -> str:
    if pct == 0:
        return "0.00%"
    precision = ".2g" if abs(pct) < 0.01 else ".2f"
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_UP
        return f"{Decimal.from_float(pct):+{precision}}%"


def read_instruction_metrics(path: Path) -> dict[str, dict]:
    instructions = {}
    for line in path.read_text().splitlines():
        summary = json.loads(line)
        problem = summary["id"]
        if problem in instructions:
            raise ValueError(f"Duplicate benchmark: {problem}")
        callgrind = next(p for p in summary["profiles"] if p["tool"] == "Callgrind")
        instructions[problem] = callgrind["data"]["total"]["metrics"]["Ir"]
    return instructions


def render_comment(results: Path, base_sha: str, head_sha: str, run_url: str) -> str:
    instructions = read_instruction_metrics(results / "head/summaries.jsonl")
    lines = [
        MARKER,
        "### Solver instruction counts",
        "",
        (
            f"main `{base_sha[:8]}` → PR `{head_sha[:8]}` · single-thread Faer · "
            f"presolve off · [benchmark run]({run_url})"
        ),
        "",
        "| Problem | main instructions | PR instructions | Change | Iterations (main → PR) | Status (main → PR) |",
        "| :--- | ---: | ---: | ---: | :---: | :--- |",
    ]
    # The artifact comes from the PR. Render only known cases, statuses and numeric fields.
    for problem, name in PROBLEMS.items():
        metric = instructions[problem]
        base_count = metric["values"]["old"]
        head_count = metric["values"]["new"]
        pct = float(metric["change"]["diff_pct"])
        if not (
            valid_count(base_count, 1)
            and valid_count(head_count, 1)
            and math.isfinite(pct)
        ):
            raise ValueError(f"Invalid instruction counts for {problem}")
        base_iters, base_status = read_outcome(results, "main", name)
        head_iters, head_status = read_outcome(results, "head", name)
        status = (
            base_status
            if base_status == head_status
            else f"{base_status} → {head_status}"
        )
        cells = [
            name,
            f"{base_count:,}",
            f"{head_count:,}",
            format_change(pct),
            f"{base_iters} → {head_iters}",
            status,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def github_items(endpoint: str, *filters: str) -> list[dict]:
    command = ["gh", "api", "--method", "GET", "--paginate", "--slurp", endpoint]
    for field in filters:
        command.extend(["-f", field])
    pages = json.loads(subprocess.check_output(command))
    return [item for page in pages for item in page]


def find_pr_number(repo: str, run: dict) -> int | None:
    head_repo = run["head_repository"]
    pulls = github_items(
        f"{repo}/pulls",
        "state=open",
        "base=main",
        f"head={head_repo['owner']['login']}:{run['head_branch']}",
    )
    for pr in pulls:
        head = pr["head"]
        if (
            head["sha"] == run["head_sha"]
            and (head["repo"] or {}).get("id") == head_repo["id"]
        ):
            return pr["number"]
    return None


def main() -> None:
    run = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"]
    repo = f"repos/{os.environ['GITHUB_REPOSITORY']}"
    results = Path("results")
    base_sha = (results / "main/sha").read_text().strip()
    head_sha = (results / "head/sha").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", base_sha) or head_sha != run["head_sha"]:
        raise ValueError("Artifact revisions do not match the benchmark run")

    pr_number = find_pr_number(repo, run)
    if pr_number is None:
        print("::notice::The PR closed or its head revision changed.")
        return

    body = render_comment(results, base_sha, head_sha, run["html_url"])
    endpoint = f"{repo}/issues/{pr_number}/comments"
    method = "POST"
    for comment in github_items(endpoint):
        is_bot = comment["user"]["login"] == "github-actions[bot]"
        if is_bot and comment["body"].startswith(MARKER):
            endpoint = f"{repo}/issues/comments/{comment['id']}"
            method = "PATCH"
            break
    subprocess.run(
        ["gh", "api", "--method", method, endpoint, "--input", "-", "--silent"],
        input=json.dumps({"body": body}),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
