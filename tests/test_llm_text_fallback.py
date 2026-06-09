"""LLM text fallback for Anthropic-compatible relays without tool_use."""

from recon_agent.agent.client import _parse_json_object


def test_parse_json_object_from_plain_or_fenced_text():
    assert _parse_json_object('{"values": {"email": "test@example.com"}}') == {
        "values": {"email": "test@example.com"}
    }
    assert _parse_json_object(
        'Here is the result:\n```json\n{"classes": [{"i": 0, "category": "auth"}]}\n```'
    ) == {"classes": [{"i": 0, "category": "auth"}]}
