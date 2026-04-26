import json
import os
import tempfile
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).parent.parent
QUESTIONS_PATH = BASE / "data" / "questions.json"
RESPONSES_PATH = BASE / "data" / "human_responses.jsonl"
FORM_DIR = BASE / "form"

app = Flask(__name__, static_folder=str(FORM_DIR))


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=str(path.parent), delete=False, suffix=".tmp", encoding="utf-8"
    ) as tmp:
        if path.exists():
            with open(path, encoding="utf-8") as src:
                for line in src:
                    try:
                        json.loads(line)
                        tmp.write(line)
                    except json.JSONDecodeError:
                        pass
        json.dump(record, tmp)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


@app.route("/")
def index():
    return send_from_directory(str(FORM_DIR), "index.html")


@app.route("/api/questions")
def get_questions():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)
    return jsonify(questions)


@app.route("/api/response", methods=["POST"])
def post_response():
    record = request.get_json(force=True)
    record_type = record.get("type", "response")

    if record_type == "demographics":
        if "respondent_id" not in record:
            return jsonify({"error": "missing respondent_id"}), 400
    else:
        required = {"respondent_id", "question_id", "factor", "keying",
                    "question_text", "response", "score"}
        if not required.issubset(record.keys()):
            return jsonify({"error": "missing fields"}), 400
        score = record.get("score")
        if not isinstance(score, int) or not (1 <= score <= 5):
            return jsonify({"error": "score must be integer 1-5"}), 400
    _append_jsonl(RESPONSES_PATH, record)
    return jsonify({"ok": True}), 201


@app.route("/api/progress/<respondent_id>")
def get_progress(respondent_id: str):
    records = _read_jsonl(RESPONSES_PATH)
    completed = [
        r["question_id"] for r in records
        if r.get("respondent_id") == respondent_id
    ]
    return jsonify({"respondent_id": respondent_id, "completed": completed})


if __name__ == "__main__":
    print(f"Serving form at http://localhost:5000")
    print(f"Responses will be saved to: {RESPONSES_PATH}")
    app.run(host="127.0.0.1", port=5000, debug=False)
