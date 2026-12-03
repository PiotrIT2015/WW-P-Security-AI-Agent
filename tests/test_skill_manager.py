
"""
Tests for SkillManager.

Stage 1 - WW-P Security AI Agent.
"""

import pytest

from pathlib import Path

from skills.manager import (
    SkillManager,
    SkillManagerError,
    InvalidSkillNameError,
    SkillNotFoundError,
)


@pytest.fixture
def skills_dir(tmp_path):

    root = tmp_path / "skills"
    root.mkdir()

    skill = root / "log-analysis"
    skill.mkdir()

    (skill / "SKILL.md").write_text(
        "# Log Analysis",
        encoding="utf-8",
    )

    return root


@pytest.fixture
def manager(skills_dir):

    return SkillManager(
        skills_dir=skills_dir,
        create_directory=False,
    )


def test_manager_initialization(manager):

    assert manager.health_check() is True


def test_discover_skills(manager):

    result = manager.discover_skills()

    assert result == ["log-analysis"]


def test_get_skill_directory(manager):

    result = manager.get_skill_directory(
        "log-analysis"
    )

    assert result.is_dir()


def test_get_skill_file(manager):

    result = manager.get_skill_file(
        "log-analysis"
    )

    assert result.name == "SKILL.md"
    assert result.is_file()


def test_has_skill(manager):

    assert manager.has_skill("log-analysis") is True


def test_missing_skill(manager):

    assert manager.has_skill("unknown-skill") is False


def test_invalid_skill_name(manager):

    with pytest.raises(InvalidSkillNameError):
        manager.get_skill_directory("../outside")


def test_absolute_path_rejected(manager):

    with pytest.raises(InvalidSkillNameError):
        manager.get_skill_directory("/tmp/evil")


def test_missing_skill_file(skills_dir):

    invalid_skill = skills_dir / "broken-skill"
    invalid_skill.mkdir()

    manager = SkillManager(
        skills_dir=skills_dir,
        create_directory=False,
    )

    assert manager.has_skill("broken-skill") is False


def test_skill_count(manager):

    assert manager.get_skill_count() == 1


def test_invalid_skill_name_characters(manager):

    with pytest.raises(InvalidSkillNameError):
        manager.validate_skill_name("Log Analysis")


def test_nonexistent_skills_directory(tmp_path):

    with pytest.raises(SkillManagerError):

        SkillManager(
            skills_dir=tmp_path / "missing",
            create_directory=False,
        )
