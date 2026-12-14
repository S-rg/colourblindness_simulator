from __future__ import annotations
import io
import os
import threading
import time
import uuid
from typing import Any, Optional
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

import profiles
import sim
import tuner

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # uploads larger than 25 MB are rejected

SESSION_IDLE_SECONDS = 60 * 60
MAX_ACTIVE_SESSIONS = 200


class SessionStore:
    """Calibration sessions keyed by id. Thread-safe; idle sessions expire, and the oldest
    are evicted when the store is full."""

    def __init__(self, idle_seconds: float = SESSION_IDLE_SECONDS, max_sessions: int = MAX_ACTIVE_SESSIONS):
        self.idle_seconds = idle_seconds
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[tuner.CalibrationSession, float]] = {}

    def _prune(self, now: float) -> None:
        expired = [sid for sid, (_, t) in self._sessions.items() if now - t > self.idle_seconds]
        for sid in expired:
            del self._sessions[sid]
        while len(self._sessions) >= self.max_sessions:
            oldest = min(self._sessions, key=lambda k: self._sessions[k][1])
            del self._sessions[oldest]

    def add(self, session: tuner.CalibrationSession) -> str:
        sid = str(uuid.uuid4())
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            self._sessions[sid] = (session, now)
        return sid

    def get(self, sid: Optional[str]) -> Optional[tuner.CalibrationSession]:
        with self._lock:
            entry = self._sessions.get(sid or "")
            if not entry:
                return None
            now = time.monotonic()
            if now - entry[1] > self.idle_seconds:
                del self._sessions[sid]
                return None
            self._sessions[sid] = (entry[0], now)
            return entry[0]

    def pop(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)

    def __len__(self) -> int:
        return len(self._sessions)


SESSIONS = SessionStore()
_ANSWER_LOCK = threading.Lock()


@app.errorhandler(413)
def too_large(_err):
    return jsonify({"error": "File too large (limit 25 MB)"}), 413


@app.route("/")
def home():
    return render_template("sim.html")


@app.route("/tune")
def tune_page():
    return render_template("tune.html")


def _parse_severity_percent(raw: Optional[str]) -> float:
    try:
        severity = float(raw if raw is not None else "100")
    except ValueError:
        raise ValueError("Invalid severity format")
    if not 0 <= severity <= 100:
        raise ValueError("Severity must be between 0 and 100")
    return severity / 100.0


def _resolve_params(source) -> dict[str, Any]:
    """Simulation params from a request's `profile`, or `type` + `severity` (0-100)."""
    profile_name = source.get("profile")
    if profile_name:
        prof = profiles.load_profile(profile_name)
        if not prof:
            raise LookupError(f"Profile '{profile_name}' not found")
        return sim.params_for_profile(prof)
    severity = _parse_severity_percent(source.get("severity"))
    return sim.get_simulation_params(source.get("type", "deuteranopia"), severity)


@app.route("/api/simulation_params", methods=["GET"])
def simulation_params():
    try:
        return jsonify(_resolve_params(request.args))
    except LookupError as e:
        return jsonify({"error": str(e)}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/simulate", methods=["POST"])
def simulate():
    if "image" not in request.files or not request.files["image"].filename:
        return jsonify({"error": "No image file provided"}), 400

    try:
        params = _resolve_params(request.form)
    except LookupError as e:
        return jsonify({"error": str(e)}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        image_np = sim.load_image_array(request.files["image"].stream)
    except Exception as e:
        return jsonify({"error": f"Failed to decode image: {str(e)}"}), 400

    output_np = sim.convert_image(image_np, params=params)

    img_io = io.BytesIO()
    Image.fromarray(output_np).save(img_io, format="PNG")
    img_io.seek(0)
    return send_file(img_io, mimetype="image/png")


@app.route("/api/profiles", methods=["GET"])
def get_profiles():
    return jsonify(profiles.list_profiles())


@app.route("/api/profiles/<name>", methods=["GET"])
def get_profile(name):
    prof = profiles.load_profile(name)
    if not prof:
        return jsonify({"error": f"Profile '{name}' not found"}), 404
    return jsonify(prof)


@app.route("/api/profiles/save", methods=["POST"])
def save_profile_endpoint():
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict) or not data.get("profile_name"):
        return jsonify({"error": "Missing profile data or name"}), 400

    try:
        saved = profiles.save_profile(data["profile_name"], data, overwrite=bool(data.get("overwrite")))
    except profiles.ProfileExistsError as e:
        return jsonify({"error": str(e), "exists": True}), 409
    except profiles.ProfileError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"status": "success", "profile": saved})


@app.route("/api/tune/start", methods=["POST"])
def start_tuning_session():
    data = request.get_json(force=True, silent=True) or {}
    user_name = str(data.get("user_name", "user")).strip()[:64] or "user"
    axes = data.get("axes", ["deutan", "protan", "tritan"])
    if not isinstance(axes, list):
        return jsonify({"error": "axes must be a list"}), 400

    session = tuner.CalibrationSession(user_name=user_name, axes=axes)
    session_id = SESSIONS.add(session)
    return jsonify(
        {
            "session_id": session_id,
            "user_name": user_name,
            "trial": session.get_current_trial(),
        }
    )


@app.route("/api/tune/trial", methods=["GET"])
def get_tuning_trial():
    session_id = request.args.get("session_id")
    session = SESSIONS.get(session_id)
    if not session:
        return jsonify({"error": "Invalid or expired session"}), 404

    return jsonify(
        {
            "session_id": session_id,
            "trial": session.get_current_trial(),
            "is_complete": session.is_complete(),
        }
    )


@app.route("/api/tune/answer", methods=["POST"])
def submit_tuning_answer():
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id")
    chosen_index = data.get("chosen_index")

    session = SESSIONS.get(session_id)
    if not session:
        return jsonify({"error": "Invalid or expired session"}), 404

    if data.get("cant_tell") or chosen_index == -1:
        chosen_index = -1
    elif chosen_index not in (0, 1, 2):
        return jsonify({"error": "chosen_index must be 0, 1, 2, or -1"}), 400

    # Sessions are mutable; serialise answers so double-clicks can't race.
    with _ANSWER_LOCK:
        feedback = session.submit_answer(int(chosen_index))
        response_data: dict[str, Any] = {"feedback": feedback}
        if session.is_complete():
            response_data["is_complete"] = True
            response_data["summary"] = session.get_summary()
            SESSIONS.pop(session_id)
        else:
            response_data["is_complete"] = False
            response_data["next_trial"] = session.get_current_trial()

    return jsonify(response_data)


if __name__ == "__main__":
    # Local-only by default. The debugger is never enabled when listening on other interfaces.
    host = os.environ.get("CBSIM_HOST", "127.0.0.1")
    debug = os.environ.get("FLASK_DEBUG") == "1" and host in ("127.0.0.1", "localhost")
    app.run(host=host, port=int(os.environ.get("CBSIM_PORT", "5000")), debug=debug)
