import re
import sys
from pathlib import Path


pattern = re.compile(
    r"^(feat|fix|docs|style|refactor|test|chore|build|ci|perf|revert)"
    r"(\([a-zA-Z0-9_.-]+\))?!?: .+"
)


commit_message_file = Path(sys.argv[1])
commit_message = commit_message_file.read_text(encoding="utf-8").splitlines()[0]

if not pattern.match(commit_message):
    print("Invalid commit message.")
    print("Expected Conventional Commit format:")
    print("  <type>: <description>")
    print("Examples:")
    print("  feat: add authentication")
    print("  fix: resolve test failure")
    print("  chore: configure pre-commit hooks")
    print("  ci: update GitHub Actions workflow")
    sys.exit(1)

sys.exit(0)
