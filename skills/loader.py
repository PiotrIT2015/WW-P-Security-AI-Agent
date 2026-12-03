
"""
skills/loader.py

Skill Loader for WW-P Security AI Agent.

Responsibilities:
- Load SKILL.md files.
- Parse YAML-style frontmatter.
- Extract Skill metadata.
- Separate metadata from instructions.
- Validate Skill definitions.
- Protect against malformed and oversized files.

Stage 2 implementation.

Python compatibility: 3.10+
"""

from __future__ import annotations

import logging
import re

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from .manager import (
    SkillManager,
    SkillManagerError,
    SkillNotFoundError,
)


logger = logging.getLogger(__name__)


class SkillLoaderError(Exception):
    """Base exception for Skill Loader."""


class SkillFormatError(SkillLoaderError):
    """Raised when a Skill document has invalid format."""


class SkillMetadataError(SkillLoaderError):
    """Raised when Skill metadata is invalid."""


@dataclass(frozen=True)
class SkillMetadata:
    """Metadata extracted from SKILL.md."""

    name: str
    description: str
    additional_fields: Dict[str, str]


@dataclass(frozen=True)
class LoadedSkill:
    """Complete loaded Skill."""

    name: str
    description: str
    instructions: str
    metadata: SkillMetadata
    skill_directory: Path
    skill_file: Path


class SkillLoader:
    """
    Loads and validates Skill definitions.

    Expected format:

    ---
    name: log-analysis
    description: Analyze system logs.
    ---

    # Log Analysis

    Instructions...
    """

    MAX_SKILL_SIZE = 1024 * 1024

    FIELD_PATTERN = re.compile(
        r"^[a-zA-Z][a-zA-Z0-9_-]*$"
    )

    def __init__(
        self,
        manager: SkillManager,
        max_skill_size: int = MAX_SKILL_SIZE,
    ) -> None:

        if not isinstance(manager, SkillManager):
            raise TypeError(
                "manager must be a SkillManager instance."
            )

        if (
            not isinstance(max_skill_size, int)
            or isinstance(max_skill_size, bool)
            or max_skill_size <= 0
        ):
            raise ValueError(
                "max_skill_size must be a positive integer."
            )

        self.manager = manager
        self.max_skill_size = max_skill_size

        logger.info("SkillLoader initialized.")

    @staticmethod
    def _parse_scalar(value: str) -> str:
        """
        Parse a simple YAML scalar.

        Supports:
        - Unquoted strings.
        - Single-quoted strings.
        - Double-quoted strings.

        Complex YAML structures are intentionally unsupported.
        """

        value = value.strip()

        if not value:
            raise SkillMetadataError(
                "Metadata value cannot be empty."
            )

        if value.startswith('"'):

            if not value.endswith('"') or len(value) < 2:
                raise SkillMetadataError(
                    "Invalid double-quoted metadata value."
                )

            import json

            try:
                parsed = json.loads(value)
            except ValueError as exc:
                raise SkillMetadataError(
                    "Invalid double-quoted metadata value."
                ) from exc

            if not isinstance(parsed, str):
                raise SkillMetadataError(
                    "Metadata values must be strings."
                )

            return parsed.strip()

        if value.startswith("'"):

            if not value.endswith("'") or len(value) < 2:
                raise SkillMetadataError(
                    "Invalid single-quoted metadata value."
                )

            return value[1:-1].replace("''", "'").strip()

        return value

    def _parse_frontmatter(
        self,
        content: str,
    ) -> tuple[Dict[str, str], str]:

        """
        Extract metadata and instruction body.

        Returns:
            (metadata, instructions)
        """

        lines = content.splitlines()

        if not lines or lines[0].strip() != "---":
            raise SkillFormatError(
                "SKILL.md must start with YAML frontmatter."
            )

        closing_index = None

        for index in range(1, len(lines)):

            if lines[index].strip() == "---":
                closing_index = index
                break

        if closing_index is None:
            raise SkillFormatError(
                "Missing closing YAML frontmatter delimiter."
            )

        metadata = {}

        for line_number, line in enumerate(
            lines[1:closing_index],
            start=2,
        ):

            stripped = line.strip()

            if not stripped or stripped.startswith("#"):
                continue

            if ":" not in stripped:
                raise SkillMetadataError(
                    f"Invalid metadata at line {line_number}."
                )

            key, value = stripped.split(":", 1)

            key = key.strip()

            if not self.FIELD_PATTERN.fullmatch(key):
                raise SkillMetadataError(
                    f"Invalid metadata key: {key!r}"
                )

            if key in metadata:
                raise SkillMetadataError(
                    f"Duplicate metadata field: {key}"
                )

            metadata[key] = self._parse_scalar(value)

        instructions = "\n".join(
            lines[closing_index + 1:]
        ).strip()

        return metadata, instructions

    def _validate_metadata(
        self,
        metadata: Dict[str, str],
        expected_name: str,
    ) -> SkillMetadata:

        if "name" not in metadata:
            raise SkillMetadataError(
                "Missing required metadata field: name."
            )

        if "description" not in metadata:
            raise SkillMetadataError(
                "Missing required metadata field: description."
            )

        name = metadata["name"]
        description = metadata["description"]

        try:
            self.manager.validate_skill_name(name)
        except SkillManagerError as exc:
            raise SkillMetadataError(
                f"Invalid Skill metadata name: {name!r}"
            ) from exc

        if name != expected_name:
            raise SkillMetadataError(
                f"Skill name mismatch: directory={expected_name!r}, "
                f"metadata={name!r}."
            )

        if not description.strip():
            raise SkillMetadataError(
                "Skill description cannot be empty."
            )

        if len(description) > 1024:
            raise SkillMetadataError(
                "Skill description exceeds 1024 characters."
            )

        additional_fields = {
            key: value
            for key, value in metadata.items()
            if key not in ("name", "description")
        }

        return SkillMetadata(
            name=name,
            description=description,
            additional_fields=additional_fields,
        )

    def load(self, name: str) -> LoadedSkill:
        """
        Load a Skill by directory name.

        The method:
        1. Resolves the Skill directory.
        2. Validates SKILL.md.
        3. Reads the document.
        4. Parses metadata.
        5. Validates instructions.
        6. Returns LoadedSkill.
        """

        try:
            skill_directory = (
                self.manager.get_skill_directory(name)
            )

            skill_file = (
                skill_directory / self.manager.SKILL_FILE
            )

            # Resolve and verify file location.
            resolved_file = skill_file.resolve(strict=True)

            if resolved_file.parent != skill_directory.resolve():
                raise SkillLoaderError(
                    "Skill file escapes its directory."
                )

            if skill_file.is_symlink():
                raise SkillLoaderError(
                    "Symbolic links are not allowed."
                )

            if not resolved_file.is_file():
                raise SkillNotFoundError(
                    f"Invalid Skill file: {name}"
                )

            file_size = resolved_file.stat().st_size

            if file_size > self.max_skill_size:
                raise SkillFormatError(
                    "SKILL.md exceeds maximum allowed size."
                )

            raw_content = resolved_file.read_bytes()

            # Check size again after reading.
            if len(raw_content) > self.max_skill_size:
                raise SkillFormatError(
                    "SKILL.md exceeds maximum allowed size."
                )

            try:
                content = raw_content.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise SkillFormatError(
                    "SKILL.md must use UTF-8 encoding."
                ) from exc

            if "\x00" in content:
                raise SkillFormatError(
                    "SKILL.md contains null bytes."
                )

            raw_metadata, instructions = (
                self._parse_frontmatter(content)
            )

            metadata = self._validate_metadata(
                raw_metadata,
                expected_name=name,
            )

            if not instructions:
                raise SkillFormatError(
                    "Skill instructions cannot be empty."
                )

            loaded_skill = LoadedSkill(
                name=metadata.name,
                description=metadata.description,
                instructions=instructions,
                metadata=metadata,
                skill_directory=skill_directory,
                skill_file=resolved_file,
            )

            logger.info(
                "Skill loaded successfully: %s",
                name,
            )

            return loaded_skill

        except SkillLoaderError:
            raise

        except SkillManagerError as exc:
            raise SkillLoaderError(
                f"Unable to resolve Skill: {name}"
            ) from exc

        except OSError as exc:
            raise SkillLoaderError(
                f"Unable to read Skill: {name}"
            ) from exc

    def load_all(self) -> Dict[str, LoadedSkill]:
        """
        Load all valid Skills.

        Invalid Skills are skipped and logged.
        """

        loaded = {}

        for name in self.manager.discover_skills():

            try:
                loaded[name] = self.load(name)

            except SkillLoaderError:

                logger.exception(
                    "Failed to load Skill: %s",
                    name,
                )

        logger.info(
            "Loaded %d Skills.",
            len(loaded),
        )

        return loaded
