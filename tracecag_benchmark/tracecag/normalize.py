"""Text normalization for cheap fingerprinting (F_cheap Tier-0)."""
import re


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[‘’]", "'", text)
    text = re.sub(r"[^\w\s'\"?.,!-]", "", text)
    return text
