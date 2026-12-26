import re
import html


def clean_text(text: str) -> str:

    text = html.unescape(str(text))

    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    text = re.sub(r"[^a-z0-9\s']", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text