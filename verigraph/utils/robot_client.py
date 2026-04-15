"""
ZeroMQ client for sending high-level robot commands to a robot execution server.

The server (not included in this release) handles perception, grasp planning,
and low-level robot control. This client sends high-level task commands and
receives success/failure responses.

Protocol: ZMQ REQ/REP with JSON-serialized messages.
"""

import zmq
import numpy as np


class RobotClient:
    """Client for communicating with a robot execution server over ZeroMQ."""

    def __init__(self, server_address="tcp://localhost:5555", timeout_ms=120000):
        """
        Args:
            server_address: ZMQ server address (e.g., "tcp://localhost:5555")
            timeout_ms: Timeout in milliseconds for waiting on server response.
                        Robot actions can take a while, so default is 2 minutes.
        """
        self.server_address: str = server_address
        self.timeout_ms: int = timeout_ms
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, 5000)
        self.socket.connect(server_address)

    def _send_request(self, request: dict) -> dict:
        """Send a JSON request and wait for a JSON response.

        Raises:
            zmq.error.Again: If the request times out.
            RuntimeError: If the server returns an error response.
        """
        self.socket.send_json(request)
        response = self.socket.recv_json()

        if not response.get("success", False):
            error_msg = response.get("error", "Unknown error from robot server")
            raise RuntimeError(f"Robot action failed: {error_msg}")

        return response

    def pick_and_place(
        self, target_obj: str, dest_obj: str, relationship: str = "on"
    ) -> dict:
        """Send a pick-and-place command to the robot server.

        Args:
            target_obj: Name of the object to pick up.
            dest_obj: Name of the destination object/surface.
            relationship: Spatial relationship for placement (e.g., "on", "in").

        Returns:
            Server response dict with at least {"success": True}.
        """
        request = {
            "command": "pick_and_place",
            "target": target_obj,
            "destination": dest_obj,
            "relationship": relationship,
        }
        return self._send_request(request)

    def go_home(self) -> dict:
        """Send the robot to its home position.

        Returns:
            Server response dict with at least {"success": True}.
        """
        return self._send_request({"command": "go_home"})

    def get_image(self) -> np.ndarray:
        """Request a camera image from the robot server.

        Returns:
            RGB image as numpy array.
        """
        import base64

        request = {"command": "get_image"}
        self.socket.send_json(request)
        response = self.socket.recv_json()
        if not response.get("success", False):
            raise RuntimeError(
                f"Failed to get image: {response.get('error', 'Unknown')}"
            )
        img_data = base64.b64decode(response["image"])
        img_array = np.frombuffer(img_data, dtype=np.uint8).reshape(response["shape"])
        return img_array

    def close(self):
        """Clean up ZMQ resources."""
        self.socket.close()
        self.context.term()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
