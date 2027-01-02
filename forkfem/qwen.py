"""Read-only commentary on recorded or verified measurements via local Ollama."""

from __future__ import annotations

from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path

from .model import real
from .queue import encode, job_id

MODELS = tuple(f"qwen3.5:{size}b" for size in ("0.8", "2", "4", "9", "27"))
DEFAULT_MODEL = "qwen3.5:9b"
MAX_REPLY = 128 * 1024


def recording():
    """The public replay's signed displacement curves. No state files are required."""
    return json.loads(Path(__file__).with_name("recording.json").read_text(encoding="utf-8"))


def _scope():
    return {
        "metric": "sampled maximum absolute sensor displacement in mm",
        "physics": "UNVALIDATED",
        "training_eligible": False,
    }


def sample_summary():
    data = recording()
    return {
        **_scope(),
        "origin": "bundled cantilever recording",
        "mode": data["mode"],
        "backend": data["backend"],
        "start_step": data["checkpoint"] * data["stride"],
        "last_step": data["steps"],
        "stride": data["stride"],
        "zero_kick_restart_matches_continuous": data["restart_equal"],
        "max_relative_energy_drift": data["drift"],
        "branches": [
            {
                "label": label,
                "kick_m_s": data["kicks"][i],
                "peak_mm": data["peaks_mm"][i],
                "numerics": data["numerics"][i],
            }
            for i, label in enumerate("ABC")
        ],
    }


def summary(lab, ids=()):
    """Positive list only. Never send user labels, IDs, paths, full fields or logs."""
    if not isinstance(ids, (list, tuple)) or len(ids) > 2:
        raise ValueError("select one job or two completed siblings")
    if not ids:
        return sample_summary()
    for uid in ids:
        job_id(uid)
    if len(ids) == 2:
        lab.compare(*ids, replay=False)
    result = {**_scope(), "origin": "local record review", "branches": []}
    for label, uid in zip("AB", ids):
        row = lab.status(uid)
        if row["status"] not in ("COMPLETED", "PAUSED"):
            raise ValueError("a completed or paused record is required")
        check = lab.review(uid, replay=False)
        if check["numerics"] != "PASS":
            raise ValueError("this record needs numerical review")
        spec = row["spec"]
        result.update(
            mode=spec["model"]["mode"],
            backend=row["backend"],
            start_step=spec["start"],
            last_step=check["last_step"],
            stride=spec["stride"],
        )
        result["branches"].append({
            "label": label,
            "status": row["status"],
            "kick_m_s": spec["kick_m_s"],
            "peak_mm": check["sampled_peak_tip_m"] * 1000,
            "final_mm": check["final_tip_m"] * 1000,
            "max_relative_energy_drift": check["max_relative_drift"],
            "numerics": check["numerics"],
        })
    return result


def impact_summary(record):
    """Fixed measurements only, for a local impact record read by Harness."""
    series, summary = record["history"], record["summary"]
    if not isinstance(summary, dict) or type(summary.get("separated")) is not bool:
        raise ValueError("invalid impact summary")
    keys = (
        "peak_force_n", "peak_center_m", "final_ball_m_s",
        "max_relative_energy_drift", "max_relative_momentum_error",
    )
    selected = {key: real(summary[key], -1e100, 1e100, key) for key in keys}
    if summary["separated"]:
        selected["first_separation_s"] = real(summary["first_separation_s"], 0, 1, "time")
    return {
        "origin": "sampled ball impact report",
        "physics": "UNVALIDATED", "training_eligible": False,
        "samples": len(series["time_s"]), "start_s": 0,
        "last_s": real(series["time_s"][-1], 0, 1e100, "last_s"),
        "separated": summary["separated"], **selected,
    }


def request_body(measurements, model=DEFAULT_MODEL, lang="en"):
    if model not in MODELS or lang not in ("en", "zh"):
        raise ValueError("unsupported model or language")
    language = "Chinese" if lang == "zh" else "English"
    instruction = (
        f"Reply in {language} in three short paragraphs. Use only the supplied data. "
        "Report sampled displacement in mm and the observation window. Compare branches "
        "only if multiple are present. State what the numerical checks establish, then "
        "suggest one further check. Sampling may miss extrema. Never infer speedup, "
        "physical validity, safety or training eligibility. Do not issue commands."
    )
    if isinstance(measurements, dict) and measurements.get("origin") == "sampled ball impact report":
        instruction = (
            f"Reply in {language} in three short paragraphs. Use only these sampled measurements. "
            "State the time window, peak force (N), peak absolute plate centre displacement (m), "
            "whether separation was observed and the final ball velocity (positive upward). "
            "Explain the reported energy and momentum errors and suggest one further check. "
            "Sampling can miss extrema. This local report is unsealed. Do not infer physical "
            "validity, safety, training eligibility or speedup. Do not issue commands."
        )
    return {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_predict": 600},
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": encode(measurements)},
        ],
    }


def ask(body, port=11434):
    """One explicit local call. No proxy discovery, redirects, tool calls or retries."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("invalid Ollama port")
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", "/api/chat", encode(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 404:
            raise ValueError("model unavailable in Ollama. Check the local model with ollama list")
        if response.status != 200:
            raise ValueError(f"Ollama returned HTTP {response.status}")
        data = response.read(MAX_REPLY + 1)
        if len(data) > MAX_REPLY:
            raise ValueError("Ollama response too large")
        obj = json.loads(data.decode("utf-8"))
        if not isinstance(obj, dict) or obj.get("done") is not True:
            raise ValueError("incomplete Ollama response")
        answer = obj.get("message")
        if not isinstance(answer, dict) or answer.get("tool_calls"):
            raise ValueError("expected plain text from Ollama")
        content = answer.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("no model text returned")
        return content.strip()
    except (HTTPException, OSError) as exc:
        raise ValueError(f"cannot reach local Ollama at 127.0.0.1:{port}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid Ollama JSON response") from exc
    finally:
        conn.close()
