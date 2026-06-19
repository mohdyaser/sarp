from __future__ import annotations

import json
import re


def parse_json_object(text: str | None) -> dict:
    cleaned = _strip_code_fence((text or "").strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        extracted = _extract_first_json_object(cleaned)
        if not extracted:
            raise ValueError("No JSON object found in model output.")
        value = json.loads(extracted)

    if not isinstance(value, dict):
        raise ValueError("Model output JSON must be an object.")
    return value


def parse_worker_json_like(text: str | None) -> dict:
    try:
        return parse_json_object(text)
    except Exception:
        source = text or ""
        decision = _extract_string_field(source, "decision")
        reason = _extract_string_field(source, "reason")
        confidence = _extract_number_field(source, "confidence")
        evidence_spans = _extract_string_array_field(source, "evidence_spans")

        if not any([decision, reason, evidence_spans, confidence is not None]):
            raise ValueError("No worker fields found in model output.")

        return {
            "decision": decision or "maybe",
            "reason": reason or "Recovered from malformed worker output.",
            "evidence_spans": evidence_spans,
            "confidence": confidence,
        }


def _strip_code_fence(text: str) -> str:
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    return None


def _extract_string_field(source: str, field: str) -> str | None:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"((?:\\.|[^"\\])*)"', source)
    if not match:
        return None
    return _unescape_jsonish_string(match.group(1))


def _extract_number_field(source: str, field: str) -> float | None:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*(-?\d+(?:\.\d+)?)', source)
    if not match:
        return None
    return float(match.group(1))


def _extract_string_array_field(source: str, field: str) -> list[str]:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*\[(.*?)\]', source, re.S)
    if not match:
        return []
    return [
        _unescape_jsonish_string(item)
        for item in re.findall(r'"((?:\\.|[^"\\])*)"', match.group(1))
    ]


def _unescape_jsonish_string(value: str) -> str:
    try:
        return json.loads(f'"{value}"')
    except json.JSONDecodeError:
        return value.replace('\\"', '"').replace("\\n", "\n")
