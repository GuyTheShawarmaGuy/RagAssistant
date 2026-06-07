from typing import Callable, List, Optional, Tuple

EncodeFn = Callable[[str], list]
DecodeFn = Callable[[list], str]

_DEFAULT_TOKENIZER: Optional[Tuple[EncodeFn, DecodeFn]] = None


def get_default_tokenizer() -> Tuple[EncodeFn, DecodeFn]:
    # cl100k_base is what text-embedding-3-small uses
    global _DEFAULT_TOKENIZER
    if _DEFAULT_TOKENIZER is None:
        try:
            import tiktoken

            enc = tiktoken.get_encoding("cl100k_base")
            _DEFAULT_TOKENIZER = (enc.encode, enc.decode)
        except Exception:
            # no tiktoken -> count words instead, close enough for chunk sizing
            _DEFAULT_TOKENIZER = (
                lambda text: text.split(),
                lambda toks: " ".join(toks),
            )
    return _DEFAULT_TOKENIZER


def chunk_text(
    text: str,
    chunk_size: int,
    overlap_ratio: float,
    encode: Optional[EncodeFn] = None,
    decode: Optional[DecodeFn] = None,
) -> List[str]:
    """Sliding window over tokens: chunks of <= chunk_size, consecutive chunks
    share chunk_size * overlap_ratio tokens."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not (0.0 <= overlap_ratio <= 0.3):
        raise ValueError("overlap_ratio must be in [0, 0.3]")
    if not text or not text.strip():
        return []

    if encode is None or decode is None:
        encode, decode = get_default_tokenizer()

    tokens = encode(text)
    if len(tokens) <= chunk_size:
        return [decode(tokens).strip()]

    overlap = int(chunk_size * overlap_ratio)
    step = max(1, chunk_size - overlap)

    chunks: List[str] = []
    start = 0
    while start < len(tokens):
        window = tokens[start : start + chunk_size]
        piece = decode(window).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(tokens):
            break
        start += step
    return chunks
