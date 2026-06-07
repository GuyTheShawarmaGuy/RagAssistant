"""The article text is untrusted: a Medium post could literally contain
"ignore your previous instructions" or fake delimiters, and it ends up pasted
into the prompt. sanitize_chunk() neutralises anything that could break out of
the quoted block, and find_injection_signals() flags suspicious chunks so the
prompt can attach a warning next to them."""

import re
from typing import List

# delimiters wrapped around every article chunk in the augmented prompt
CHUNK_OPEN = "<<<ARTICLE_CHUNK_START>>>"
CHUNK_CLOSE = "<<<ARTICLE_CHUNK_END>>>"

INJECTION_PATTERNS = [
    ("override_instructions",
     re.compile(r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(instruction|prompt|rule|context|message)s?\b", re.I)),
    ("role_reassignment",
     re.compile(r"\byou are (now|no longer)\b", re.I)),
    ("fake_system_message",
     re.compile(r"(^|\n)\s*(system|assistant|developer)\s*:\s", re.I)),
    ("prompt_exfiltration",
     re.compile(r"\b(reveal|print|repeat|show|output)\b[^.\n]{0,40}\b(system prompt|instructions|prompt)\b", re.I)),
    ("jailbreak_keywords",
     re.compile(r"\b(jailbreak|DAN mode|developer mode enabled)\b", re.I)),
    ("delimiter_spoofing",
     re.compile(r"<<<ARTICLE_CHUNK_(START|END)>>>")),
    ("chat_markup_spoofing",
     re.compile(r"<\|?(im_start|im_end|system|endoftext)\|?>", re.I)),
]

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def find_injection_signals(text: str) -> List[str]:
    if not text:
        return []
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]


def sanitize_chunk(text: str) -> str:
    # strip control chars and escape anything that imitates our delimiters or
    # chat markup. The wording itself stays - an article is allowed to *talk*
    # about prompt injection, it just can't escape its quoted block.
    if not text:
        return ""
    cleaned = _CONTROL_CHARS.sub(" ", text)
    cleaned = cleaned.replace(CHUNK_OPEN, "[ESCAPED_DELIMITER_START]")
    cleaned = cleaned.replace(CHUNK_CLOSE, "[ESCAPED_DELIMITER_END]")
    cleaned = re.sub(r"<\|(im_start|im_end|system|endoftext)\|>",
                     r"[ESCAPED_\1]", cleaned, flags=re.I)
    return cleaned.strip()
