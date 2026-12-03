
"""
Example: WW-P Security AI Agent - Skill Loader.

Demonstrates loading and displaying a Skill.
"""

from skills import SkillManager, SkillLoader


def main():

    # Initialize Skill Manager
    manager = SkillManager()

    # Initialize Skill Loader
    loader = SkillLoader(manager)

    # Load Skill
    skill = loader.load("log-analysis")

    # Display metadata
    print("=" * 50)
    print("WW-P SECURITY AI AGENT - SKILL LOADER")
    print("=" * 50)

    print("\nName:", skill.name)
    print("Description:", skill.description)

    print("\nInstructions:")
    print("-" * 50)

    print(skill.instructions)

    print("-" * 50)

    print("\nSkill loaded successfully.")


if __name__ == "__main__":
    main()
