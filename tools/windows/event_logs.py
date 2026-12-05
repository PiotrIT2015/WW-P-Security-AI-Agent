"""
tools/windows/event_logs.py

Read-only Windows Event Log tool.

WW-P Security AI Agent

Features:
    - Windows Event Log API through pywin32.
    - System, Application and Security channels.
    - Event ID filtering.
    - Event level filtering.
    - Maximum event count.
    - Structured XML parsing.
    - Controlled access-denied handling.
    - Explicit Windows handle cleanup.

Security:
    - Read-only operations.
    - No PowerShell or shell execution.
    - No arbitrary channel names.
    - Strict argument validation.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from typing import Any

import win32evtlog

from authentication.auth import UserContext
from tools.base import BaseTool


# =============================================================================
# Constants
# =============================================================================

ALLOWED_LOGS = {
    "System",
    "Application",
    "Security",
}

EVENT_LEVELS = {
    1: "Critical",
    2: "Error",
    3: "Warning",
    4: "Information",
    5: "Verbose",
}

MAX_EVENTS_LIMIT = 100

MAX_DATA_FIELDS = 30

MAX_FIELD_LENGTH = 1000


# =============================================================================
# Tool
# =============================================================================

class ReadWindowsEventLogsTool(BaseTool):
    """
    Read Windows Event Logs.

    This tool performs read-only access to selected Windows
    Event Log channels.

    Supported channels:
        System
        Application
        Security
    """

    name = "read_windows_event_logs"

    description = (
        "Read recent Windows Event Log entries from an allowed "
        "channel. Supports filtering by Event ID and event level. "
        "Read-only operation. Available channels: System, "
        "Application and Security."
    )

    required_roles = {
        "analyst",
        "admin",
    }

    input_schema = {
        "type": "object",

        "properties": {

            "log_name": {
                "type": "string",
                "enum": [
                    "System",
                    "Application",
                    "Security",
                ],
            },

            "max_events": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
            },

            "level": {
                "type": "integer",
                "enum": [
                    1,
                    2,
                    3,
                    4,
                    5,
                ],
            },

            "event_id": {
                "type": "integer",
                "minimum": 0,
                "maximum": 65535,
            },
        },

        "required": [
            "log_name",
        ],

        "additionalProperties": False,
    }

    # =========================================================================
    # Public execution interface
    # =========================================================================

    def execute(
        self,
        arguments: dict[str, Any],
        user: UserContext,
    ) -> dict[str, Any]:
        """
        Execute a read-only Windows Event Log query.

        Args:
            arguments:
                log_name
                max_events
                level
                event_id

            user:
                Authenticated user context.

        Returns:
            Structured dictionary containing events or an error.
        """

        try:
            self._validate_arguments(arguments)

            log_name = arguments["log_name"]

            max_events = arguments.get(
                "max_events",
                20,
            )

            level = arguments.get("level")

            event_id = arguments.get("event_id")

            query_handle = None

            events = []

            try:
                query_string = self._build_query(
                    level=level,
                    event_id=event_id,
                )

                flags = (
                    win32evtlog.EvtQueryChannelPath
                    | win32evtlog.EvtQueryReverseDirection
                )

                query_handle = win32evtlog.EvtQuery(
                    log_name,
                    flags,
                    query_string,
                )

                events = win32evtlog.EvtNext(
                    query_handle,
                    max_events,
                    1000,
                )

                parsed_events = []

                for event_handle in events:

                    try:
                        xml_data = win32evtlog.EvtRender(
                            event_handle,
                            win32evtlog.EvtRenderEventXml,
                        )

                        parsed_event = self._parse_event(
                            xml_data
                        )

                        if parsed_event is not None:
                            parsed_events.append(
                                parsed_event
                            )

                    finally:
                        self._close_handle(
                            event_handle
                        )

                events = []

                return {
                    "success": True,
                    "log_name": log_name,
                    "events_count": len(parsed_events),
                    "max_events": max_events,
                    "filters": {
                        "level": level,
                        "event_id": event_id,
                    },
                    "events": parsed_events,
                    "error": None,
                }

            finally:

                # Close any event handles not already closed.
                for event_handle in events:
                    self._close_handle(
                        event_handle
                    )

                # Close query handle.
                self._close_handle(
                    query_handle
                )

        except ValueError:
            return {
                "success": False,
                "log_name": arguments.get("log_name"),
                "events_count": 0,
                "events": [],
                "error": {
                    "code": "invalid_arguments",
                    "message": "Invalid tool arguments.",
                },
            }

        except Exception as error:

            if self._is_access_denied(error):
                code = "access_denied"
                message = (
                    "Insufficient permissions to read "
                    "this Windows Event Log."
                )
            else:
                code = "event_log_error"
                message = "Windows Event Log query failed."

            return {
                "success": False,
                "log_name": arguments.get("log_name"),
                "events_count": 0,
                "events": [],
                "error": {
                    "code": code,
                    "message": message,
                },
            }

    # =========================================================================
    # Argument validation
    # =========================================================================

    def _validate_arguments(
        self,
        arguments: dict[str, Any],
    ) -> None:
        """
        Validate arguments independently of ToolExecutor.

        This provides defense in depth.
        """

        if not isinstance(arguments, dict):
            raise ValueError(
                "Arguments must be a dictionary."
            )

        unexpected = (
            set(arguments.keys())
            - {
                "log_name",
                "max_events",
                "level",
                "event_id",
            }
        )

        if unexpected:
            raise ValueError(
                "Unexpected arguments."
            )

        log_name = arguments.get("log_name")

        if log_name not in ALLOWED_LOGS:
            raise ValueError(
                "Unsupported Windows Event Log channel."
            )

        max_events = arguments.get(
            "max_events",
            20,
        )

        if (
            not isinstance(max_events, int)
            or isinstance(max_events, bool)
            or not 1 <= max_events <= MAX_EVENTS_LIMIT
        ):
            raise ValueError(
                "max_events must be an integer between 1 and 100."
            )

        level = arguments.get("level")

        if level is not None:

            if (
                not isinstance(level, int)
                or isinstance(level, bool)
                or level not in EVENT_LEVELS
            ):
                raise ValueError(
                    "Invalid event level."
                )

        event_id = arguments.get("event_id")

        if event_id is not None:

            if (
                not isinstance(event_id, int)
                or isinstance(event_id, bool)
                or not 0 <= event_id <= 65535
            ):
                raise ValueError(
                    "Invalid Event ID."
                )

    # =========================================================================
    # Query construction
    # =========================================================================

    @staticmethod
    def _build_query(
        level: int | None = None,
        event_id: int | None = None,
    ) -> str:
        """
        Build a restricted XPath query.

        Only numeric filter values are accepted.
        No user-controlled XPath expressions are allowed.
        """

        conditions = []

        if event_id is not None:
            conditions.append(
                f"EventID={event_id}"
            )

        if level is not None:
            conditions.append(
                f"Level={level}"
            )

        if not conditions:
            return "*"

        expression = " and ".join(
            conditions
        )

        return (
            f"*[System[{expression}]]"
        )

    # =========================================================================
    # XML parsing
    # =========================================================================

    @staticmethod
    def _parse_event(
        xml_data: str,
    ) -> dict[str, Any] | None:
        """
        Parse Windows Event XML into a structured dictionary.
        """

        try:
            root = ET.fromstring(
                xml_data
            )

            system = root.find(
                "{*}System"
            )

            if system is None:
                return None

            provider_element = system.find(
                "{*}Provider"
            )

            time_element = system.find(
                "{*}TimeCreated"
            )

            execution_element = system.find(
                "{*}Execution"
            )

            security_element = system.find(
                "{*}Security"
            )

            event_id_element = system.find(
                "{*}EventID"
            )

            level_element = system.find(
                "{*}Level"
            )

            record_id_element = system.find(
                "{*}EventRecordID"
            )

            channel_element = system.find(
                "{*}Channel"
            )

            computer_element = system.find(
                "{*}Computer"
            )

            event_id = (
                int(event_id_element.text)
                if event_id_element is not None
                and event_id_element.text
                else None
            )

            level = (
                int(level_element.text)
                if level_element is not None
                and level_element.text
                else None
            )

            event_data = []

            event_data_element = root.find(
                "{*}EventData"
            )

            if event_data_element is not None:

                for item in list(event_data_element):

                    if len(event_data) >= MAX_DATA_FIELDS:
                        break

                    value = "".join(
                        item.itertext()
                    )

                    event_data.append({
                        "name": item.attrib.get(
                            "Name"
                        ),
                        "value": value[:MAX_FIELD_LENGTH],
                    })

            execution = {}

            if execution_element is not None:

                execution = {
                    "process_id": execution_element.attrib.get(
                        "ProcessID"
                    ),
                    "thread_id": execution_element.attrib.get(
                        "ThreadID"
                    ),
                }

            return {
                "provider": (
                    provider_element.attrib.get("Name")
                    if provider_element is not None
                    else None
                ),

                "event_id": event_id,

                "level": level,

                "level_name": EVENT_LEVELS.get(
                    level,
                    "Unknown",
                ),

                "timestamp": (
                    time_element.attrib.get("SystemTime")
                    if time_element is not None
                    else None
                ),

                "record_id": (
                    int(record_id_element.text)
                    if record_id_element is not None
                    and record_id_element.text
                    else None
                ),

                "channel": (
                    channel_element.text
                    if channel_element is not None
                    else None
                ),

                "computer": (
                    computer_element.text
                    if computer_element is not None
                    else None
                ),

                "user_sid": (
                    security_element.attrib.get("UserID")
                    if security_element is not None
                    else None
                ),

                "execution": execution,

                "event_data": event_data,
            }

        except (
            ET.ParseError,
            ValueError,
            TypeError,
        ):
            return None

    # =========================================================================
    # Handle management
    # =========================================================================

    @staticmethod
    def _close_handle(
        handle: Any,
    ) -> None:
        """
        Safely close a PyHANDLE.
        """

        if handle is None:
            return

        close_method = getattr(
            handle,
            "Close",
            None,
        )

        if callable(close_method):

            try:
                close_method()

            except Exception:
                pass

    # =========================================================================
    # Error classification
    # =========================================================================

    @staticmethod
    def _is_access_denied(
        error: Exception,
    ) -> bool:
        """
        Identify Windows access-denied errors.
        """

        # ERROR_ACCESS_DENIED
        # ERROR_PRIVILEGE_NOT_HELD

        access_denied_codes = {
            5,
            1314,
        }

        error_code = getattr(
            error,
            "winerror",
            None,
        )

        if error_code in access_denied_codes:
            return True

        if error.args and isinstance(
            error.args[0],
            int,
        ):

            if error.args[0] in access_denied_codes:
                return True

        return False