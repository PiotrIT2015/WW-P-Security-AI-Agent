
"""
Tests for SkillLoader.

Stage 2 - WW-P Security AI Agent.
"""

import pytest

from skills import (
    SkillManager,
    SkillLoader,
    SkillLoaderError,
    SkillFormatError,
    SkillMetadataError,
)


@pytest.fixture
def skills_dir(tmp_path):

    root = tmp_path / "skills"
    root.mkdir()

    skill = root / "log-analysis"
    skill.mkdir()

    (skill / "SKILL.md").write_text(
        """---
name: log-analysis
description: Analyze system logs.
---

# Log Analysis

Analyze suspicious system events.
""",
        encoding="utf-8",
    )

    return root


@pytest.fixture
def manager(skills_dir):

    return SkillManager(
        skills_dir=skills_dir,
        create_directory=False,
    )


@pytest.fixture
def loader(manager):

    return SkillLoader(manager)


def test_loader_initialization(loader):

    assert loader.manager is not None


def test_load_skill(loader):

    skill = loader.load("log-analysis")

    assert skill.name == "log-analysis"


def test_load_description(loader):

    skill = loader.load("log-analysis")

    assert skill.description == "Analyze system logs."


def test_load_instructions(loader):

    skill = loader.load("log-analysis")

    assert "# Log Analysis" in skill.instructions
    assert "Analyze suspicious system events." in skill.instructions


def test_load_metadata(loader):

    skill = loader.load("log-analysis")

    assert skill.metadata.name == "log-analysis"
    assert skill.metadata.description == "Analyze system logs."


def test_load_skill_paths(loader):

    skill = loader.load("log-analysis")

    assert skill.skill_directory.is_dir()
    assert skill.skill_file.is_file()


def test_missing_skill(loader):

    with pytest.raises(SkillLoaderError):

        loader.load("unknown-skill")


def test_missing_frontmatter(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        "# Log Analysis",
        encoding="utf-8",
    )

    manager = SkillManager(skills_dir, False)
    loader = SkillLoader(manager)

    with pytest.raises(SkillFormatError):

        loader.load("log-analysis")


def test_missing_closing_frontmatter(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: log-analysis
description: Analyze logs.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillFormatError):

        loader.load("log-analysis")


def test_missing_name_metadata(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
description: Analyze logs.
---

Instructions.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillMetadataError):

        loader.load("log-analysis")


def test_missing_description_metadata(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: log-analysis
---

Instructions.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillMetadataError):

        loader.load("log-analysis")


def test_skill_name_mismatch(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: threat-intelligence
description: Analyze threats.
---

Instructions.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillMetadataError):

        loader.load("log-analysis")


def test_duplicate_metadata(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: log-analysis
name: another-skill
description: Analyze logs.
---

Instructions.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillMetadataError):

        loader.load("log-analysis")


def test_empty_instructions(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: log-analysis
description: Analyze logs.
---
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillFormatError):

        loader.load("log-analysis")


def test_empty_description(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: log-analysis
description: ""
---

Instructions.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillMetadataError):

        loader.load("log-analysis")


def test_invalid_utf8(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_bytes(b"\xff\xfe\xfa")

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    with pytest.raises(SkillFormatError):

        loader.load("log-analysis")


def test_oversized_skill(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        "A" * 2048,
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False),
        max_skill_size=1024,
    )

    with pytest.raises(SkillFormatError):

        loader.load("log-analysis")


def test_load_all(loader):

    result = loader.load_all()

    assert "log-analysis" in result
    assert len(result) == 1


def test_additional_metadata(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: log-analysis
description: Analyze logs.
license: MIT
---

Instructions.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    skill = loader.load("log-analysis")

    assert skill.metadata.additional_fields["license"] == "MIT"


def test_quoted_metadata(skills_dir):

    skill_file = (
        skills_dir / "log-analysis" / "SKILL.md"
    )

    skill_file.write_text(
        """---
name: log-analysis
description: "Analyze system logs."
---

Instructions.
""",
        encoding="utf-8",
    )

    loader = SkillLoader(
        SkillManager(skills_dir, False)
    )

    skill = loader.load("log-analysis")

    assert skill.description == "Analyze system logs."
