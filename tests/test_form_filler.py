"""Generic form-value synthesis and validation-repair contracts."""

import pytest

from recon_agent.agent.form_filler import fill_form, refine_form_values
from recon_agent.store.models import FormSpec


class _Client:
    enabled = True

    def __init__(self, values):
        self.values = values
        self.calls = []

    async def complete_json(self, system, user, schema, label=""):
        self.calls.append((system, user, schema, label))
        return {"values": self.values}


@pytest.mark.asyncio
async def test_heuristics_fill_id_only_constraints_and_skip_non_editable_fields():
    client = _Client({})
    form = FormSpec(
        action="https://example.test/profile",
        method="post",
        fields=[
            {
                "tag": "input",
                "type": "text",
                "id": "display-name",
                "selector": "#display-name",
                "autocomplete": "name",
                "minlength": "12",
                "maxlength": "20",
            },
            {
                "tag": "input",
                "type": "number",
                "name": "quantity",
                "min": "5",
                "max": "10",
            },
            {
                "tag": "select",
                "type": "select",
                "name": "role",
                "options": [
                    {"value": "", "label": "Choose", "disabled": True},
                    {"value": "reader", "label": "Reader", "disabled": False},
                ],
            },
            {"tag": "input", "type": "hidden", "name": "csrf", "value": "keep"},
            {"tag": "input", "type": "text", "name": "locked", "readonly": True},
        ],
    )

    values = await fill_form(form, client, threshold=10)

    assert values["display-name"] == "Test Userxxx"
    assert values["quantity"] == "5"
    assert values["role"] == "reader"
    assert "csrf" not in values
    assert "locked" not in values
    assert form.filled_by == "heuristic"
    assert client.calls == []


@pytest.mark.asyncio
async def test_pattern_constraint_uses_llm_with_exact_field_schema():
    client = _Client({"code": "ABC-1234"})
    form = FormSpec(
        action="https://example.test/invite",
        method="post",
        fields=[
            {
                "tag": "input",
                "type": "text",
                "id": "code",
                "selector": "#code",
                "label": "Invite code",
                "pattern": "[A-Z]{3}-[0-9]{4}",
                "required": True,
            }
        ],
    )

    values = await fill_form(form, client, threshold=3)

    assert values == {"code": "ABC-1234"}
    assert form.filled_by == "llm"
    _, user, schema, label = client.calls[0]
    assert "[A-Z]{3}-[0-9]{4}" in user
    assert schema["properties"]["values"]["required"] == ["code"]
    assert label == "form_fill"


@pytest.mark.asyncio
async def test_validation_repair_sends_browser_evidence_and_current_values():
    client = _Client({"email": "test@example.com"})
    form = FormSpec(
        action="https://example.test/contact",
        method="post",
        fields=[
            {
                "tag": "input",
                "type": "email",
                "name": "email",
                "selector": "#email",
                "required": True,
            }
        ],
    )

    repaired = await refine_form_values(
        form,
        {"email": "not-an-email"},
        [
            {
                "key": "email",
                "message": "Please include an @",
                "validity": {"typeMismatch": True},
            }
        ],
        client,
    )

    assert repaired == {"email": "test@example.com"}
    assert "not-an-email" in client.calls[0][1]
    assert "typeMismatch" in client.calls[0][1]
