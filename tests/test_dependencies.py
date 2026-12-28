import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_space_requirements_match_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    requirements = (ROOT / "requirements.txt").read_text().split()

    assert sorted(requirements) == sorted(project["dependencies"])
