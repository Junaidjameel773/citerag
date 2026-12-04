import re
from pathlib import Path

from citerag import __version__

CHANGELOG = (Path(__file__).resolve().parent.parent / "CHANGELOG.md").read_text()


def test_current_version_has_changelog_section():
    # Bumping __version__ without a matching "## [x.y.z] - date" section fails here.
    heading = rf"^## \[{re.escape(__version__)}\] - \d{{4}}-\d{{2}}-\d{{2}}$"
    assert re.search(heading, CHANGELOG, re.M)


def test_versions_are_newest_first():
    versions = re.findall(r"^## \[(\d+)\.(\d+)\.(\d+)\]", CHANGELOG, re.M)
    parsed = [tuple(map(int, v)) for v in versions]
    assert parsed == sorted(parsed, reverse=True)
