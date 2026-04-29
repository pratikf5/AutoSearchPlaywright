"""
Auto-fix loop for AutonomousTester.

Runs tests via runner.py, reads failures from the JSON report, asks GitHub
Copilot to patch tests/test_suite.py, and loops until coverage_score == 1.0
or a stopping condition is hit.

Three hard stopping guards (all configurable via CLI flags):
  --max-iterations N     Absolute cap on total loop runs           (default: 10)
  --stagnation-limit N   Stop after N runs with no score progress  (default: 3)
  --min-improvement F    Score delta required to count as progress  (default: 0.01)

Requirements:
  A GitHub account with an active Copilot subscription.
  Token resolution order:
    1. --github-token <token>  (CLI arg)
    2. GITHUB_TOKEN env var
    3. `gh auth token`         (GitHub CLI — recommended)
  No extra packages required — urllib is used for the API call.

Usage:
    uv run autofix.py
    uv run autofix.py --max-iterations 15 --model gpt-4o-mini
    uv run autofix.py --stagnation-limit 2 --github-token <PAT>
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# File paths (mirrors constants in runner.py)
# ---------------------------------------------------------------------------

REPORT_FILE = Path(".report.json")
TEST_SUITE = Path("tests/test_suite.py")
BACKUP_SUITE = Path("tests/test_suite.bak.py")
RUN_LOG = Path("autofix_run.log")

# GitHub Copilot API endpoints
_COPILOT_TOKEN_URL = "https://api.github.com/copilot_internal/v2/token"
_COPILOT_CHAT_URL = "https://api.githubcopilot.com/chat/completions"


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

def run_runner(iteration: int) -> tuple[dict, float]:
    """
    Invoke `uv run runner.py` and return (stats dict, coverage_score).
    Writes all stdout+stderr to RUN_LOG so failures are inspectable.
    """
    description = f"autofix-iter-{iteration}"
    cmd = ["uv", "run", "runner.py", "--description", description]

    print(f"  → uv run runner.py --description {description!r}")
    with open(RUN_LOG, "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)

    return _parse_report()


def _parse_report() -> tuple[dict, float]:
    """Parse .report.json. Returns (stats, coverage_score). Safe if file missing."""
    if not REPORT_FILE.exists():
        return {"passed": 0, "failed": 0, "errors": 0, "total": 0}, 0.0

    with open(REPORT_FILE) as f:
        report = json.load(f)

    summary = report.get("summary", {})
    passed = summary.get("passed", 0)
    failed = summary.get("failed", 0)
    errors = summary.get("error", 0)
    total = summary.get("total", passed + failed + errors)

    score = round(passed / total, 4) if total > 0 else 0.0
    return {"passed": passed, "failed": failed, "errors": errors, "total": total}, score


# ---------------------------------------------------------------------------
# Failure extraction
# ---------------------------------------------------------------------------

def extract_failures() -> str:
    """
    Pull failing test names + tracebacks from .report.json.
    Returns a formatted string ready to be inserted into an LLM prompt.
    """
    if not REPORT_FILE.exists():
        return "No report file found — runner may have crashed."

    with open(REPORT_FILE) as f:
        report = json.load(f)

    failures = []
    for test in report.get("tests", []):
        if test.get("outcome") in ("failed", "error"):
            node_id = test.get("nodeid", "unknown")
            # Prefer 'call' stage; fall back to 'setup' for errors
            stage = test.get("call") or test.get("setup") or {}
            longrepr = stage.get("longrepr", "(no traceback captured)")
            failures.append(f"TEST: {node_id}\n{longrepr}")

    if not failures:
        return "No failure details found in the report."

    return "\n\n---\n\n".join(failures)


# ---------------------------------------------------------------------------
# GitHub Copilot API (via urllib — no extra dependencies)
# ---------------------------------------------------------------------------

def _resolve_github_token(provided: str | None) -> str:
    """
    Resolve a GitHub OAuth token using three sources in priority order:
      1. Value passed via --github-token CLI flag
      2. GITHUB_TOKEN environment variable
      3. Output of `gh auth token` (GitHub CLI)
    Raises RuntimeError if none are available.
    """
    if provided:
        return provided
    token = os.environ.get("GITHUB_TOKEN", "")
    if token:
        return token
    try:
        result = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True, text=True, check=True,
        )
        token = result.stdout.strip()
        if token:
            return token
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    raise RuntimeError(
        "No GitHub token found.\n"
        "  Option 1: run `gh auth login` (recommended — uses GitHub CLI)\n"
        "  Option 2: set the GITHUB_TOKEN environment variable\n"
        "  Option 3: pass --github-token <PAT>"
    )


def _get_copilot_session_token(github_token: str) -> str:
    """
    Exchange a GitHub OAuth/PAT token for a short-lived Copilot session token.
    The session token is what the chat completions endpoint accepts.
    """
    req = urllib.request.Request(
        _COPILOT_TOKEN_URL,
        headers={
            "Authorization": f"token {github_token}",
            "Accept": "application/json",
            "User-Agent": "autofix-py/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            return data["token"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(
            f"Failed to get Copilot session token (HTTP {exc.code}): {detail}\n"
            "Make sure your GitHub account has an active GitHub Copilot subscription."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error fetching Copilot token: {exc.reason}") from exc


def _call_copilot(copilot_token: str, model: str, messages: list[dict]) -> str:
    """
    POST to the GitHub Copilot chat completions endpoint and return the reply.
    Raises RuntimeError on API errors so the caller can handle gracefully.
    """
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": 0.2, "stream": False}
    ).encode()

    req = urllib.request.Request(
        _COPILOT_CHAT_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {copilot_token}",
            "Content-Type": "application/json",
            "Editor-Version": "vscode/1.96.0",
            "Editor-Plugin-Version": "copilot-chat/0.24.0",
            "Copilot-Integration-Id": "vscode-chat",
            "Openai-Intent": "conversation-panel",
            "User-Agent": "autofix-py/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read())
            return body["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"Copilot API error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling Copilot: {exc.reason}") from exc


def fix_failing_tests(copilot_token: str, model: str, failures: str, current_suite: str) -> str:
    """
    Ask GitHub Copilot to fix the failing tests.
    Returns the complete, corrected content of tests/test_suite.py.
    """
    system = (
        "You are an expert Playwright test engineer. "
        "You will be given a Python test file (tests/test_suite.py) and a list of failing tests "
        "with their error messages and tracebacks.\n\n"
        "Your task: fix the failing tests so they pass.\n\n"
        "Rules you must follow:\n"
        "- Return ONLY the complete corrected Python file — no explanation, no markdown fences.\n"
        "- Use Playwright's expect() for all assertions. Never use time.sleep().\n"
        "- Prefer role/label selectors (get_by_role, get_by_label, get_by_text) over CSS class selectors.\n"
        "- If a test cannot realistically be fixed (the page or element genuinely does not exist), "
        "  remove that test function entirely.\n"
        "- Do NOT add new test functions — only fix or remove the failing ones.\n"
        "- Preserve all currently passing tests exactly as-is.\n"
        "- The file must remain valid Python that pytest can collect without errors.\n"
    )

    user = (
        f"Here is the current tests/test_suite.py:\n\n"
        f"```python\n{current_suite}\n```\n\n"
        f"The following tests are failing:\n\n{failures}\n\n"
        "Return the complete fixed tests/test_suite.py with no extra commentary."
    )

    return _call_copilot(copilot_token, model, [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

def _git_commit(message: str) -> None:
    subprocess.run(["git", "add", "tests/test_suite.py"], check=True)
    subprocess.run(["git", "commit", "-m", message], check=True)


def _git_revert_suite() -> None:
    """Hard-revert test_suite.py to the last committed version."""
    subprocess.run(["git", "checkout", "tests/test_suite.py"], check=True)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-fix loop: run tests, call LLM to fix failures, repeat until passing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--max-iterations", type=int, default=10,
        help="Hard cap on total loop iterations.",
    )
    parser.add_argument(
        "--stagnation-limit", type=int, default=3,
        help="Stop after this many consecutive runs with no meaningful score improvement.",
    )
    parser.add_argument(
        "--min-improvement", type=float, default=0.01,
        help="Minimum coverage_score delta required to count as real progress.",
    )
    parser.add_argument(
        "--model", default="gpt-4o",
        help="GitHub Copilot model name (e.g. gpt-4o, gpt-4o-mini, claude-3.5-sonnet).",
    )
    parser.add_argument(
        "--github-token", default=None,
        help="GitHub PAT with Copilot access. Falls back to GITHUB_TOKEN env var, then `gh auth token`.",
    )
    args = parser.parse_args()

    # Resolve GitHub token and exchange it for a Copilot session token once,
    # before the loop starts — avoids redundant token exchanges per iteration.
    try:
        github_token = _resolve_github_token(args.github_token)
        print("Authenticating with GitHub Copilot...")
        copilot_token = _get_copilot_session_token(github_token)
        print("  ✓ Copilot session token obtained.")
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    # best_score starts at -1.0 so the very first run always counts as an improvement
    best_score: float = -1.0
    stagnation_count: int = 0

    print("=" * 60)
    print("AutonomousTester — AutoFix Loop")
    print(f"  max_iterations  : {args.max_iterations}")
    print(f"  stagnation_limit: {args.stagnation_limit}")
    print(f"  min_improvement : {args.min_improvement}")
    print(f"  model           : {args.model} (via GitHub Copilot)")
    print("=" * 60)

    for iteration in range(1, args.max_iterations + 1):
        print(f"\n[Iteration {iteration}/{args.max_iterations}]")

        # ── 1. Run tests ─────────────────────────────────────────────────────
        stats, score = run_runner(iteration)
        print(
            f"  passed={stats['passed']}  failed={stats['failed']}  "
            f"errors={stats['errors']}  coverage_score={score:.4f}"
        )

        # ── 2. Success guard ─────────────────────────────────────────────────
        if score == 1.0:
            print("\n✓ coverage_score = 1.0 — all tests passing. Loop complete.")
            break

        # ── 3. Stagnation tracking ────────────────────────────────────────────
        improvement = score - best_score
        if improvement >= args.min_improvement:
            best_score = score
            stagnation_count = 0
            print(f"  ↑ Score improved by {improvement:.4f} → new best: {best_score:.4f}")
        else:
            stagnation_count += 1
            print(
                f"  → No meaningful improvement ({improvement:+.4f} < {args.min_improvement}). "
                f"Stagnation streak: {stagnation_count}/{args.stagnation_limit}"
            )

        # ── 4. Stagnation guard ───────────────────────────────────────────────
        if stagnation_count >= args.stagnation_limit:
            print(
                f"\n✗ Stopping: score has not improved for {args.stagnation_limit} "
                f"consecutive runs.\n"
                f"  Final coverage_score : {score:.4f}\n"
                f"  Best coverage_score  : {best_score:.4f}\n"
                f"  Tip: inspect {RUN_LOG} and snapshots/ to diagnose remaining failures."
            )
            break

        # ── 5. Max-iterations guard (no LLM call on the final iteration) ──────
        if iteration == args.max_iterations:
            print(
                f"\n✗ Reached max iterations ({args.max_iterations}). Stopping.\n"
                f"  Final coverage_score : {score:.4f}\n"
                f"  Best coverage_score  : {best_score:.4f}"
            )
            break

        # ── 6. Extract failures and call LLM ─────────────────────────────────
        failures = extract_failures()
        current_suite = TEST_SUITE.read_text()

        # Save a backup so the user can always restore manually
        shutil.copy(TEST_SUITE, BACKUP_SUITE)
        print(
            f"  Backup saved to {BACKUP_SUITE}.\n"
            f"  Calling {args.model} to fix "
            f"{stats['failed'] + stats['errors']} failing test(s)..."
        )

        try:
            fixed_suite = fix_failing_tests(copilot_token, args.model, failures, current_suite)
        except RuntimeError as exc:
            print(f"\n✗ LLM call failed: {exc}\n  Stopping loop to avoid wasting tokens.")
            break

        # ── 7. Apply fix and commit ───────────────────────────────────────────
        TEST_SUITE.write_text(fixed_suite)
        _git_commit(
            f"autofix: iter {iteration} — fix failing tests (score was {score:.4f})"
        )
        print(f"  Fix applied and committed.")


if __name__ == "__main__":
    main()
