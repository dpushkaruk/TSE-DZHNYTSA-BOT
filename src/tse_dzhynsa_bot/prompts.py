"""Prompts are files in prompts/, never strings in code (Lab 3, design.md 5.3).

Every LLM run logs the prompt's path and sha256, so editing a prompt file gives a new
hash on the next run while the old run still names the exact text it used (git history).
Placeholders use string.Template ($post, $context, ...) so JSON braces in a prompt are safe.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Prompt:
    path: str  # relative to the repo root, as written in configs/rag.yaml
    text: str
    sha256: str

    def render(self, **values: str) -> str:
        return Template(self.text).substitute(**values)

    def mlflow_params(self, role: str) -> dict[str, str]:
        return {f"prompt_{role}_path": self.path, f"prompt_{role}_sha256": self.sha256[:12]}


def file_sha256(path: Path) -> str:
    # bytes with normalised line endings: a Windows checkout gives the same hash as Linux
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(rel_path: str, root: Path = ROOT) -> Prompt:
    path = root / rel_path
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return Prompt(path=rel_path, text=text, sha256=file_sha256(path))
