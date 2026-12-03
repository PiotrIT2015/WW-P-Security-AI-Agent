"""
skills/registry.py

Skill Registry for WW-P Security AI Agent.

Responsibilities:
- Register loaded Skills.
- Retrieve registered Skills.
- Remove Skills.
- Search registered Skills.
- Load and register Skills using SkillLoader.
- Manage concurrent registry access.

Stage 3 implementation.

Python compatibility: 3.10+
"""

from __future__ import annotations

import logging
from threading import RLock
from typing import Dict, List, Optional

from .loader import (
    SkillLoader,
    SkillLoaderError,
    LoadedSkill,
)


logger = logging.getLogger(__name__)


class SkillRegistryError(Exception):
    """Base exception for Skill Registry."""


class DuplicateSkillError(SkillRegistryError):
    """Raised when a Skill is already registered."""


class SkillNotRegisteredError(SkillRegistryError):
    """Raised when a Skill is not registered."""


class SkillRegistry:
    """
    Central in-memory registry for loaded Agent Skills.

    Registry stores LoadedSkill objects.

    It does not execute Skill instructions.
    """

    def __init__(
        self,
        loader: SkillLoader,
    ) -> None:

        if not isinstance(loader, SkillLoader):
            raise TypeError(
                "loader must be a SkillLoader instance."
            )

        self.loader = loader

        self._skills: Dict[str, LoadedSkill] = {}

        self._lock = RLock()

        logger.info("SkillRegistry initialized.")

    def register(
        self,
        skill: LoadedSkill,
        overwrite: bool = False,
    ) -> LoadedSkill:
        """
        Register a loaded Skill.

        Args:
            skill:
                LoadedSkill instance.

            overwrite:
                Allow replacing an existing Skill.

        Returns:
            Registered LoadedSkill.
        """

        if not isinstance(skill, LoadedSkill):
            raise TypeError(
                "skill must be a LoadedSkill instance."
            )

        if not isinstance(overwrite, bool):
            raise TypeError(
                "overwrite must be a boolean."
            )

        try:
            self.loader.manager.validate_skill_name(
                skill.name
            )
        except Exception as exc:
            raise SkillRegistryError(
                "Invalid Skill name."
            ) from exc

        if skill.metadata.name != skill.name:
            raise SkillRegistryError(
                "Skill metadata name does not match Skill name."
            )

        if not skill.instructions.strip():
            raise SkillRegistryError(
                "Skill instructions cannot be empty."
            )

        with self._lock:

            if (
                skill.name in self._skills
                and not overwrite
            ):
                raise DuplicateSkillError(
                    f"Skill already registered: {skill.name}"
                )

            self._skills[skill.name] = skill

        logger.info(
            "Skill registered: %s",
            skill.name,
        )

        return skill

    def load_skill(
        self,
        name: str,
        overwrite: bool = False,
    ) -> LoadedSkill:
        """
        Load a Skill using SkillLoader and register it.
        """

        try:
            skill = self.loader.load(name)

        except SkillLoaderError:
            raise

        return self.register(
            skill,
            overwrite=overwrite,
        )

    def load_all(
        self,
        overwrite: bool = False,
    ) -> Dict[str, LoadedSkill]:
        """
        Load all discoverable Skills and register them.

        Invalid Skills are skipped by SkillLoader.
        Existing entries are preserved unless overwrite=True.

        Returns:
            Dictionary of successfully registered Skills.
        """

        loaded_skills = self.loader.load_all()

        registered = {}

        for name, skill in loaded_skills.items():

            try:
                result = self.register(
                    skill,
                    overwrite=overwrite,
                )

                registered[name] = result

            except SkillRegistryError:

                logger.exception(
                    "Unable to register Skill: %s",
                    name,
                )

        logger.info(
            "Registered %d Skills.",
            len(registered),
        )

        return registered

    def get(self, name: str) -> LoadedSkill:
        """
        Retrieve a registered Skill.
        """

        with self._lock:

            skill = self._skills.get(name)

            if skill is None:
                raise SkillNotRegisteredError(
                    f"Skill not registered: {name}"
                )

            return skill

    def has_skill(self, name: str) -> bool:
        """
        Check whether a Skill is registered.
        """

        with self._lock:
            return name in self._skills

    def unregister(self, name: str) -> bool:
        """
        Remove a Skill from the registry.

        Returns:
            True if removed, False if not registered.
        """

        with self._lock:

            if name not in self._skills:
                return False

            del self._skills[name]

        logger.info(
            "Skill unregistered: %s",
            name,
        )

        return True

    def list_skills(self) -> List[str]:
        """
        Return sorted names of registered Skills.
        """

        with self._lock:
            return sorted(self._skills.keys())

    def get_all(self) -> Dict[str, LoadedSkill]:
        """
        Return a snapshot of registered Skills.
        """

        with self._lock:
            return dict(self._skills)

    def search(
        self,
        query: str,
    ) -> List[LoadedSkill]:
        """
        Search Skills by name, description or instructions.
        """

        if not isinstance(query, str):
            raise TypeError(
                "query must be a string."
            )

        query = query.strip().casefold()

        if not query:
            return []

        with self._lock:

            results = []

            for skill in self._skills.values():

                searchable_content = (
                    skill.name
                    + " "
                    + skill.description
                    + " "
                    + skill.instructions
                ).casefold()

                if query in searchable_content:
                    results.append(skill)

            return sorted(
                results,
                key=lambda skill: skill.name,
            )

    def count(self) -> int:
        """
        Return number of registered Skills.
        """

        with self._lock:
            return len(self._skills)

    def clear(self) -> None:
        """
        Remove all registered Skills.
        """

        with self._lock:
            self._skills.clear()

        logger.info("SkillRegistry cleared.")

    def health_check(self) -> bool:
        """
        Check registry availability.
        """

        with self._lock:
            return isinstance(self._skills, dict)