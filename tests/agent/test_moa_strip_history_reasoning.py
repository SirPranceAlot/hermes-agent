"""MoA: stored reasoning must not reach an Anthropic aggregator as plain assistant text.

Unsigned stored reasoning is demoted to a text block by the Anthropic converter; dozens of those in
history trigger Anthropic's ``reasoning_extraction`` refusal.
"""

from agent.anthropic_adapter import build_anthropic_kwargs
from agent.moa_loop import _is_anthropic_runtime, _strip_history_reasoning

REASONING = "I'm following the system prompt's rule to open with a Topic line and planning the next check."


def _history():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "check the bucket"},
        {
            "role": "assistant", "content": "Topic: bucket\n\nI will check it.",
            "reasoning_content": REASONING, "reasoning": REASONING,
            "reasoning_details": [{"type": "thinking", "thinking": REASONING}],
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "ok"},
        {"role": "assistant", "content": "Topic: bucket\n\nDone.", "reasoning_content": REASONING},
        {"role": "user", "content": "thanks"},
    ]


def _assistant_texts(kwargs):
    return [
        b["text"] for m in kwargs["messages"] if m["role"] == "assistant"
        for b in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}])
        if isinstance(b, dict) and b.get("type") == "text"
    ]


def _wire(messages):
    tools = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {"type": "object"}}}]
    return build_anthropic_kwargs(
        "claude-sonnet-5-5", messages, tools, 1000, {"enabled": True, "effort": "max"},
        base_url="https://api.anthropic.com",
    )


def test_unstripped_history_demotes_reasoning_to_text():
    # Documents the trigger: without the strip, stored reasoning goes out as assistant text.
    assert any(REASONING in t for t in _assistant_texts(_wire(_history())))


def test_stripped_history_sends_no_reasoning_text_and_keeps_answers():
    texts = _assistant_texts(_wire(_strip_history_reasoning(_history())))
    assert not any(REASONING in t for t in texts)
    assert any("I will check it." in t for t in texts) and any("Done." in t for t in texts)


def test_strip_keeps_tool_calls_and_does_not_mutate_input():
    history = _history()
    stripped = _strip_history_reasoning(history)
    assert stripped[2]["tool_calls"] == history[2]["tool_calls"]
    assert "reasoning_content" in history[2] and "reasoning_content" not in stripped[2]
    assert stripped[1] is history[1]


def test_only_anthropic_runtimes_are_stripped():
    assert _is_anthropic_runtime({"provider": "anthropic", "model": "claude-sonnet-5-5"})
    assert _is_anthropic_runtime({"provider": "bedrock", "api_mode": "anthropic_messages"})
    assert not _is_anthropic_runtime({"provider": "bedrock-mantle-responses", "api_mode": "codex_responses"})
