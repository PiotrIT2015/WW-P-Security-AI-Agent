"""
Tests for SkillRegistry.

Stage 3 - WW-P Security AI Agent.
"""

import pytest

from skills import (
    SkillManager,
    SkillLoader,
    SkillRegistry,
    LoadedSkill,
    DuplicateSkillError,
    SkillNotRegisteredError,
    SkillRegistryError,
)


@pytest.fixture
def skills_dir(tmp_path):

    root = tmp_path / "skills"
    root.mkdir()

    skill_data = {
        "log-analysis": (
            "Analyze system logs.",
            "# Log Analysis\n\nAnalyze suspicious events.",
        ),
        "threat-intelligence": (
            "Analyze security threats.",
            "# Threat Intelligence\n\nAnalyze suspicious IP addresses.",
        ),
    }

    for name, (description, instructions) in skill_data.items():

        skill_dir = root / name
        skill_dir.mkdir()

        content = (
            f"---\n"
            f"name: {name}\n"
            f"description: {description}\n"
            f"---\n\n"
            f"{instructions}\n"
        )

        (skill_dir / "SKILL.md").write_text(
            content,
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


@pytest.fixture
def registry(loader):

    return SkillRegistry(loader)


@pytest.fixture
def loaded_skill(loader):

    return loader.load("log-analysis")


def test_registry_initialization(registry):

    assert registry.health_check() is True
    assert registry.count() == 0


def test_register_skill(registry, loaded_skill):

    result = registry.register(loaded_skill)

    assert result.name == "log-analysis"
    assert registry.count() == 1


def test_get_skill(registry, loaded_skill):

    registry.register(loaded_skill)

    result = registry.get("log-analysis")

    assert result.name == "log-analysis"


def test_has_skill(registry, loaded_skill):

    registry.register(loaded_skill)

    assert registry.has_skill("log-analysis") is True
    assert registry.has_skill("unknown-skill") is False


def test_duplicate_registration(registry, loaded_skill):

    registry.register(loaded_skill)

    with pytest.raises(DuplicateSkillError):

        registry.register(loaded_skill)


def test_overwrite_skill(registry, loaded_skill):

    registry.register(loaded_skill)

    result = registry.register(
        loaded_skill,
        overwrite=True,
    )

    assert result.name == "log-analysis"
    assert registry.count() == 1


def test_missing_skill(registry):

    with pytest.raises(SkillNotRegisteredError):

        registry.get("unknown-skill")


def test_unregister_skill(registry, loaded_skill):

    registry.register(loaded_skill)

    result = registry.unregister("log-analysis")

    assert result is True
    assert registry.count() == 0


def test_unregister_missing_skill(registry):

    result = registry.unregister("unknown-skill")

    assert result is False


def test_list_skills(registry, loader):

    registry.load_all()

    result = registry.list_skills()

    assert result == [
        "log-analysis",
        "threat-intelligence",
    ]


def test_get_all(registry):

    registry.load_all()

    result = registry.get_all()

    assert len(result) == 2
    assert "log-analysis" in result


def test_search_by_name(registry):

    registry.load_all()

    result = registry.search("log-analysis")

    assert len(result) == 1
    assert result[0].name == "log-analysis"


def test_search_by_description(registry):

    registry.load_all()

    result = registry.search("security threats")

    assert len(result) == 1
    assert result[0].name == "threat-intelligence"


def test_search_by_instructions(registry):

    registry.load_all()

    result = registry.search("suspicious events")

    assert len(result) == 1
    assert result[0].name == "log-analysis"


def test_search_empty_query(registry):

    assert registry.search("") == []
    assert registry.search("   ") == []


def test_search_invalid_query(registry):

    with pytest.raises(TypeError):

        registry.search(123)


def test_load_skill(registry):

    result = registry.load_skill("log-analysis")

    assert result.name == "log-analysis"
    assert registry.has_skill("log-analysis")


def test_load_all(registry):

    result = registry.load_all()

    assert len(result) == 2
    assert registry.count() == 2


def test_load_all_without_overwrite(registry):

    registry.load_all()

    result = registry.load_all()

    assert result == {}
    assert registry.count() == 2


def test_load_all_with_overwrite(registry):

    registry.load_all()

    result = registry.load_all(overwrite=True)

    assert len(result) == 2
    assert registry.count() == 2


def test_invalid_registration(registry):

    with pytest.raises(TypeError):

        registry.register("invalid-skill")


def test_invalid_loader():

    with pytest.raises(TypeError):

        SkillRegistry("invalid-loader")


def test_clear_registry(registry):

    registry.load_all()

    registry.clear()

    assert registry.count() == 0
    assert registry.list_skills() == []


def test_snapshot_is_independent(registry):

    registry.load_all()

    snapshot = registry.get_all()

    snapshot.clear()

    assert registry.count() == 2


def test_invalid_overwrite_type(registry, loaded_skill):

    with pytest.raises(TypeError):

        registry.register(
            loaded_skill,
            overwrite="yes",
        )


def test_metadata_name_mismatch(registry, loaded_skill):

    from dataclasses import replace

    invalid_skill = replace(
        loaded_skill,
        metadata=replace(
            loaded_skill.metadata,
            name="threat-intelligence",
        ),
    )

    with pytest.raises(SkillRegistryError):

        registry.register(invalid_skill)