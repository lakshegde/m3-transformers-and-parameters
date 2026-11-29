"""LLM inference helpers (Groq API and HuggingFace AutoModelForCausalLM)."""

import os


def generate_with_groq(
    prompt: str,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> str:
    """Generate text via the Groq API (requires GROQ_API_KEY)."""
    if not os.environ.get("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY environment variable is not set.")
    from groq import Groq

    client = Groq()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""
