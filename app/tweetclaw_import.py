import json
from io import BytesIO, StringIO

import pandas as pd


TEXT_FIELDS = ("text", "tweet", "tweet_text", "full_text", "content", "body")
CONTAINER_FIELDS = ("tweets", "data", "items", "results", "statuses")


def load_tweetclaw_rows(uploaded_file):
    """Read a TweetClaw export uploaded through Streamlit."""
    raw = uploaded_file.getvalue()
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        source = pd.read_csv(BytesIO(raw))
        records = source.to_dict(orient="records")
    elif name.endswith((".jsonl", ".ndjson")):
        records = [
            record
            for line in raw.decode("utf-8").splitlines()
            if line.strip()
            for record in _coerce_records(json.loads(line))
        ]
    else:
        records = list(_coerce_records(json.load(StringIO(raw.decode("utf-8")))))

    rows = [
        {"text": text}
        for record in records
        if (text := _first_text(record))
    ]
    return pd.DataFrame(rows)


def _coerce_records(payload):
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        return []

    for key in CONTAINER_FIELDS:
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]

    return [payload]


def _first_text(record):
    for key in TEXT_FIELDS:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    nested = record.get("tweet")
    if isinstance(nested, dict):
        return _first_text(nested)

    return ""
