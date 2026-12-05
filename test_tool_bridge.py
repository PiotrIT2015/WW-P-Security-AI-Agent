from agent_runtime import build_runtime
from llm.tool_calling import ToolCall

runtime = build_runtime()

try:
    print("\n=== AUTHENTICATION ===")

    username = input("Username: ")
    password = input("Password: ")

    user = runtime.authenticate(
        username=username,
        password=password,
    )

    if user is None:
        print("Authentication failed.")
        raise SystemExit(1)

    print("Authenticated:", user.username)
    print("User ID:", user.user_id)
    print("Role:", user.role)

    print("\n=== TOOL EXECUTION ===")

    tool_call = ToolCall(
        name="read_windows_event_logs",
        arguments={
            "log_name": "System",
            "max_events": 3,
        },
    )

    results = runtime.agent.tool_bridge.execute_tool_calls(
        tool_calls=[tool_call],
        user=user,
    )

    for result in results:
        print("\nTool:", result.tool_name)
        print("Success:", result.success)
        print("Error:", result.error)
        print("Output:", result.output)

finally:
    if "user" in locals() and user is not None:
        runtime.logout(user)
        print("\nSession revoked.")