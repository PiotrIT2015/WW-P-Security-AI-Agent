
"""Deterministic automatic Skill selection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .registry import SkillRegistry
from .loader import LoadedSkill


@dataclass(frozen=True)
class SkillSelection:
    """Result of automatic Skill selection."""

    skill: Optional[LoadedSkill]
    score: float
    reason: str

    @property
    def selected(self) -> bool:
        return self.skill is not None


class SkillSelector:
    """
    Select the most relevant Skill using deterministic lexical scoring.

    The selector does not execute tools and does not change permissions.
    """

    STOPWORDS = {
        "a", "an", "the", "and", "or", "but",
        "for", "with", "using", "use",
        "what", "how", "when", "where",
        "can", "could", "would", "should",
        "please", "this", "that", "these", "those",
        "from", "into", "about", "are", "is",
        "was", "were", "be", "been", "being",
        "do", "does", "did", "to", "of", "in",
        "on", "at", "by", "as", "it",
        "analyze", "analysis", "identify",
        "information", "available",
    }

    PHRASE_BONUSES = {
        "system logs": 0.15,
        "log analysis": 0.15,
        "security incident": 0.20,
        "incident analysis": 0.15,
        "threat intelligence": 0.20,
        "indicators of compromise": 0.20,
        "suspicious ip": 0.15,
    }

    def __init__(
        self,
        registry: SkillRegistry,
        min_score: float = 0.20,
        min_margin: float = 0.08,
    ) -> None:
        if not isinstance(registry, SkillRegistry):
            raise TypeError(
                "registry must be a SkillRegistry instance."
            )

        if not 0.0 <= min_score <= 1.0:
            raise ValueError(
                "min_score must be between 0.0 and 1.0."
            )

        if not 0.0 <= min_margin <= 1.0:
            raise ValueError(
                "min_margin must be between 0.0 and 1.0."
            )

        self.registry = registry
        self.min_score = min_score
        self.min_margin = min_margin

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize text for matching."""

        return re.sub(
            r"\s+",
            " ",
            text.lower().strip(),
        )

    @classmethod
    def _tokens(cls, text: str) -> set[str]:
        """Extract meaningful words from text."""

        normalized = cls._normalize(text)

        tokens = re.findall(
            r"\b[a-z0-9][a-z0-9_-]*\b",
            normalized,
        )

        return {
            token
            for token in tokens
            if token not in cls.STOPWORDS
            and (len(token) > 2 or token == "ip")
        }

    @staticmethod
    def _skill_text(skill: LoadedSkill) -> str:
        """Build searchable text from a Skill."""

        return " ".join(
            [
                skill.name,
                skill.description,
                skill.instructions,
            ]
        )

    def _score(
        self,
        prompt: str,
        skill: LoadedSkill,
        document_frequency: dict[str, int],
        total_skills: int,
    ) -> float:
        """Calculate relevance score for one Skill."""

        prompt_tokens = self._tokens(prompt)
        skill_tokens = self._tokens(
            self._skill_text(skill)
        )

        if not prompt_tokens or not skill_tokens:
            return 0.0

        total_weight = 0.0
        matched_weight = 0.0

        for token in prompt_tokens:
            frequency = document_frequency.get(
                token,
                0,
            )

            # Rare terms are more informative.
            weight = 1.0 + (
                (total_skills - frequency)
                / max(total_skills, 1)
            )

            total_weight += weight

            if token in skill_tokens:
                matched_weight += weight

        if total_weight == 0:
            return 0.0

        score = matched_weight / total_weight

        normalized_prompt = self._normalize(prompt)
        normalized_skill = self._normalize(
            self._skill_text(skill)
        )

        for phrase, bonus in self.PHRASE_BONUSES.items():
            if (
                phrase in normalized_prompt
                and phrase in normalized_skill
            ):
                score += bonus

        return min(score, 1.0)

    def select(self, prompt: str) -> SkillSelection:
        """Return the best matching Skill or an empty selection."""

        if not isinstance(prompt, str):
            raise TypeError(
                "prompt must be a string."
            )

        if not prompt.strip():
            return SkillSelection(
                skill=None,
                score=0.0,
                reason="Empty prompt.",
            )

        # get_all() returns a dictionary:
        # {skill_name: LoadedSkill}
        skills_dict = self.registry.get_all()

        # IMPORTANT:
        # Iterate over dictionary values, not keys.
        skills = list(skills_dict.values())

        if not skills:
            return SkillSelection(
                skill=None,
                score=0.0,
                reason="No Skills are registered.",
            )

        if not self._tokens(prompt):
            return SkillSelection(
                skill=None,
                score=0.0,
                reason="No meaningful keywords found.",
            )

        skill_tokens = {
            skill.name: self._tokens(
                self._skill_text(skill)
            )
            for skill in skills
        }

        document_frequency: dict[str, int] = {}

        for tokens in skill_tokens.values():
            for token in tokens:
                document_frequency[token] = (
                    document_frequency.get(token, 0) + 1
                )

        scored = [
            (
                self._score(
                    prompt,
                    skill,
                    document_frequency,
                    len(skills),
                ),
                skill,
            )
            for skill in skills
        ]

        scored.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        best_score, best_skill = scored[0]

        if best_score < self.min_score:
            return SkillSelection(
                skill=None,
                score=best_score,
                reason=(
                    "No Skill reached the minimum "
                    "confidence threshold."
                ),
            )

        if len(scored) > 1:
            second_score = scored[1][0]
            margin = best_score - second_score

            if margin < self.min_margin:
                return SkillSelection(
                    skill=None,
                    score=best_score,
                    reason=(
                        "Ambiguous Skill selection. "
                        "The best match is not sufficiently "
                        "better than the second match."
                    ),
                )

        return SkillSelection(
            skill=best_skill,
            score=best_score,
            reason=(
                f"Selected '{best_skill.name}' "
                f"with score {best_score:.3f}."
            ),
        )
