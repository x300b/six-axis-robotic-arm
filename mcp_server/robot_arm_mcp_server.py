"""Cursor MCP server for the Webots 6-DOF robot arm."""

import json
import math
import os
import socket
import uuid

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, field_validator


PROTOCOL_VERSION = 1
HOST = os.environ.get("ROBOT_ARM_HOST", "127.0.0.1")
PORT = int(os.environ.get("ROBOT_ARM_PORT", "8765"))
CONNECT_TIMEOUT = 1.0
RESPONSE_TIMEOUT = 2.0
MAX_RESPONSE_BYTES = 65_536

if HOST != "127.0.0.1":
    raise RuntimeError("ROBOT_ARM_HOST must be 127.0.0.1 for local-only operation.")
if not 1 <= PORT <= 65_535:
    raise RuntimeError("ROBOT_ARM_PORT must be between 1 and 65535.")


mcp = FastMCP("webots-robot-arm")


class JointPositionsInput(BaseModel):
    """Validated six-axis target passed to Webots in radians."""

    model_config = ConfigDict(extra="forbid")

    positions: list[float] = Field(min_length=6, max_length=6)

    @field_validator("positions", mode="before")
    @classmethod
    def validate_positions(cls, positions):
        if not isinstance(positions, list) or len(positions) != 6:
            raise ValueError("positions must contain exactly 6 numeric values.")

        validated = []
        for index, value in enumerate(positions, start=1):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"joint{index} target must be a number.")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"joint{index} target must be finite.")
            validated.append(value)
        return validated


class WebotsConnectionError(RuntimeError):
    """Raised when the local Webots controller cannot be reached."""


class WebotsCommandError(RuntimeError):
    """Raised when Webots rejects a well-formed request."""


def _receive_json_line(connection):
    received = bytearray()
    while b"\n" not in received:
        chunk = connection.recv(4096)
        if not chunk:
            break
        received.extend(chunk)
        if len(received) > MAX_RESPONSE_BYTES:
            raise WebotsConnectionError(
                f"Webots response exceeds {MAX_RESPONSE_BYTES} bytes."
            )

    if not received:
        raise WebotsConnectionError("Webots closed the connection without a response.")

    line = bytes(received).split(b"\n", 1)[0]
    try:
        response = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WebotsConnectionError(f"Invalid JSON response from Webots: {error}") from error
    if not isinstance(response, dict):
        raise WebotsConnectionError("Webots response must be a JSON object.")
    return response


def _call_webots(action, payload=None):
    request_id = uuid.uuid4().hex
    request = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "action": action,
        "payload": payload or {},
    }
    encoded = (
        json.dumps(request, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")

    try:
        with socket.create_connection(
            (HOST, PORT), timeout=CONNECT_TIMEOUT
        ) as connection:
            connection.settimeout(RESPONSE_TIMEOUT)
            connection.sendall(encoded)
            response = _receive_json_line(connection)
    except (OSError, TimeoutError) as error:
        raise WebotsConnectionError(
            f"Cannot reach the Webots controller at {HOST}:{PORT}: {error}"
        ) from error

    if response.get("protocol_version") != PROTOCOL_VERSION:
        raise WebotsConnectionError("Webots returned an incompatible protocol version.")
    if response.get("request_id") != request_id:
        raise WebotsConnectionError("Webots returned a mismatched request identifier.")
    if not response.get("ok"):
        error = response.get("error", {})
        if isinstance(error, dict):
            error_type = error.get("type", "WebotsCommandError")
            message = error.get("message", "Webots rejected the command.")
        else:
            error_type = "WebotsCommandError"
            message = str(error)
        raise WebotsCommandError(f"{error_type}: {message}")

    result = response.get("result")
    if not isinstance(result, dict):
        raise WebotsConnectionError("Webots response result must be a JSON object.")
    return result


@mcp.tool()
def get_joint_positions() -> dict:
    """Return the six measured Webots arm joint positions in radians."""
    return _call_webots("get_joint_positions")


@mcp.tool()
def set_joint_positions(positions: list[float]) -> dict:
    """Command exactly six arm joint targets in radians."""
    command = JointPositionsInput(positions=positions)
    return _call_webots(
        "set_joint_positions",
        {"positions": command.positions},
    )


@mcp.tool()
def move_home() -> dict:
    """Move all six arm joints to the zero-radian home position."""
    return _call_webots("move_home")


@mcp.tool()
def open_gripper() -> dict:
    """Open both simulated gripper fingers."""
    return _call_webots("open_gripper")


@mcp.tool()
def close_gripper() -> dict:
    """Close both simulated gripper fingers."""
    return _call_webots("close_gripper")


@mcp.tool()
def get_robot_status() -> dict:
    """Return arm, gripper, connection, and simulation status."""
    return _call_webots("get_robot_status")


@mcp.tool()
def check_webots_connection() -> dict:
    """Check whether the local Webots controller is accepting commands."""
    try:
        result = _call_webots("ping")
        result["connected"] = True
        return result
    except (WebotsConnectionError, WebotsCommandError) as error:
        return {
            "connected": False,
            "endpoint": f"{HOST}:{PORT}",
            "error": str(error),
        }


@mcp.tool()
def pause_simulation() -> dict:
    """Pause Webots while leaving the MCP command bridge responsive."""
    return _call_webots("pause_simulation")


@mcp.tool()
def resume_simulation() -> dict:
    """Resume Webots in real-time mode."""
    return _call_webots("resume_simulation")


@mcp.tool()
def reset_simulation() -> dict:
    """Reset Webots physics/time and restore the arm to home with an open gripper."""
    return _call_webots("reset_simulation")


if __name__ == "__main__":
    mcp.run(transport="stdio")
