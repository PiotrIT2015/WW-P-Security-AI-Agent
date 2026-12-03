
"""
skills/manager.py

Skill Manager for WW-P Security AI Agent.

Responsibilities:
- Manage the Skills directory.
- Discover available Skills.
- Validate Skill directory structure.
- Resolve Skill paths safely.
- Prevent path traversal attacks.

Stage 1 implementation.

Python compatibility: 3.10+
"""

from __future__ import annotations

import logging
import re

from pathlib import Path
from typing import List, Optional


logger = logging.getLogger(__name__)


class SkillManagerError(Exception):
    """Base exception for Skill Manager."""


class InvalidSkillNameError(SkillManagerError):
    """Raised when a Skill name is invalid."""


class SkillNotFoundError(SkillManagerError):
    """Raised when a Skill cannot be found."""


class SkillManager:
    """
    Manages the filesystem structure of Agent Skills.

    This component does not load or execute Skill instructions.
    Loading is reserved for Stage 2.
    """

    SKILL_FILE = "SKILL.md"

    SKILL_NAME_PATTERN = re.compile(
        r"^[a-z0-9]+(?:-[a-z0-9]+)*$"
    )

    def __init__(
        self,
        skills_dir: Optional[Path] = None,
        create_directory: bool = True,
    ) -> None:
        """
        Initialize Skill Manager.

        Args:
            skills_dir:
                Root directory containing Skills.
                Defaults to the current skills package directory.

            create_directory:
                Whether to create the directory if missing.
        """

        if skills_dir is None:
            skills_dir = Path(__file__).resolve().parent

        self.skills_dir = Path(skills_dir).resolve()

        if create_directory:
            self.skills_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        if not self.skills_dir.exists():
            raise SkillManagerError(
                f"Skills directory does not exist: {self.skills_dir}"
            )

        if not self.skills_dir.is_dir():
            raise SkillManagerError(
                f"Skills path is not a directory: {self.skills_dir}"
            )

        logger.info(
            "SkillManager initialized: %s",
            self.skills_dir,
        )

    @staticmethod
    def validate_skill_name(name: str) -> str:
        """
        Validate Skill directory name.

        Allowed format:
            security-incident-analysis
            threat-intelligence
            log-analysis

        Prevents:
            ../
            absolute paths
            invalid characters
        """

        if not isinstance(name, str):
            raise InvalidSkillNameError(
                "Skill name must be a string."
            )

        if not name or not SkillManager.SKILL_NAME_PATTERN.fullmatch(name):
            raise InvalidSkillNameError(
                f"Invalid Skill name: {name!r}"
            )

        return name

    def _resolve_skill_directory(self, name: str) -> Path:
        """
        Resolve Skill directory and verify filesystem boundaries.
        """

        name = self.validate_skill_name(name)

        candidate = self.skills_dir / name

        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError as exc:
            raise SkillNotFoundError(
                f"Skill not found: {name}"
            ) from exc

        # Prevent symlink-based directory escape.
        if resolved.parent != self.skills_dir:
            raise SkillManagerError(
                f"Skill directory escapes Skills root: {name}"
            )

        if candidate.is_symlink():
            raise SkillManagerError(
                f"Symbolic links are not allowed for Skills: {name}"
            )

        if not resolved.is_dir():
            raise SkillNotFoundError(
                f"Skill is not a directory: {name}"
            )

        return resolved

    def get_skill_directory(self, name: str) -> Path:
        """
        Return a validated Skill directory.

        A valid Skill must contain SKILL.md.
        """

        skill_dir = self._resolve_skill_directory(name)

        skill_file = skill_dir / self.SKILL_FILE

        if skill_file.is_symlink():
            raise SkillManagerError(
                f"Symbolic links are not allowed for {self.SKILL_FILE}"
            )

        if not skill_file.is_file():
            raise SkillNotFoundError(
                f"Missing {self.SKILL_FILE} in Skill: {name}"
            )

        return skill_dir

    def get_skill_file(self, name: str) -> Path:
        """
        Return the SKILL.md path.

        The file is not read at this stage.
        """

        skill_dir = self.get_skill_directory(name)

        return skill_dir / self.SKILL_FILE

    def has_skill(self, name: str) -> bool:
        """
        Check whether a valid Skill exists.
        """

        try:
            self.get_skill_directory(name)
            return True

        except SkillNotFoundError:
            return False

    def discover_skills(self) -> List[str]:
        """
        Discover all valid Skills.

        Returns:
            Sorted list of Skill names.
        """

        discovered = []

        for candidate in self.skills_dir.iterdir():

            if not candidate.is_dir():
                continue

            if candidate.is_symlink():
                logger.warning(
                    "Skipping symbolic link: %s",
                    candidate.name,
                )
                continue

            if not self.SKILL_NAME_PATTERN.fullmatch(candidate.name):
                continue

            try:
                self.get_skill_directory(candidate.name)

            except SkillManagerError:
                logger.warning(
                    "Skipping invalid Skill: %s",
                    candidate.name,
                )
                continue

            discovered.append(candidate.name)

        discovered.sort()

        logger.info(
            "Discovered %d Skills.",
            len(discovered),
        )

        return discovered

    def get_skill_count(self) -> int:
        """
        Return number of discovered Skills.
        """

        return len(self.discover_skills())

    def health_check(self) -> bool:
        """
        Check whether the Skills directory is accessible.
        """

        return (
            self.skills_dir.exists()
            and self.skills_dir.is_dir()
        )
