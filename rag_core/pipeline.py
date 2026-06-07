"""question -> embed -> Pinecone -> gpt-5-mini, shaped like the API expects."""

from typing import Callable, Dict, List, Optional

from . import config, prompts, retrieval


def answer_question(
    question: str,
    top_k: Optional[int] = None,
    embed_fn: Callable[[str], List[float]] = None,
    query_fn: Callable[..., List[Dict]] = None,
    chat_fn: Callable[[str, str], str] = None,
) -> Dict:
    config.validate()
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    # the fn arguments exist so tests can swap in fakes
    embed_fn = embed_fn or retrieval.embed_query
    query_fn = query_fn or retrieval.query_index
    chat_fn = chat_fn or retrieval.chat_completion

    vector = embed_fn(question)
    contexts = query_fn(vector, top_k=top_k or config.TOP_K)

    system_prompt = prompts.SYSTEM_PROMPT
    user_prompt = prompts.build_user_prompt(question, contexts)
    response_text = chat_fn(system_prompt, user_prompt)

    return {
        "response": response_text,
        "context": [
            {
                "article_id": ctx["article_id"],
                "title": ctx["title"],
                "chunk": ctx["chunk"],
                "score": ctx["score"],
            }
            for ctx in contexts
        ],
        "Augmented_prompt": {
            "System": system_prompt,
            "User": user_prompt,
        },
    }
