"""
Example: WW-P Security AI Agent - Skill Registry.
"""

from skills import (
    SkillManager,
    SkillLoader,
    SkillRegistry,
)


def main():

    # Initialize components
    manager = SkillManager()

    loader = SkillLoader(manager)

    registry = SkillRegistry(loader)

    # Discover and register Skills
    registered = registry.load_all()

    print("=" * 55)
    print("WW-P SECURITY AI AGENT - SKILL REGISTRY")
    print("=" * 55)

    print("\nRegistered Skills:")

    for name in registry.list_skills():

        skill = registry.get(name)

        print(f"\nName: {skill.name}")
        print(f"Description: {skill.description}")

    print("\n" + "=" * 55)

    print("Total registered Skills:", registry.count())

    # Search example
    print("\nSearching for: security")

    results = registry.search("security")

    for skill in results:

        print(
            f"Found: {skill.name} - {skill.description}"
        )

    print("\nRegistry health:", registry.health_check())

    print("\nSkill Registry initialized successfully.")


if __name__ == "__main__":
    main()