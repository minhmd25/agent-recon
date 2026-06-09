"""Form filler heuristics for semantic SPA controls."""

from recon_agent.agent.form_filler import _heuristic_value, _simple_math_captcha_answer


def test_text_field_with_email_label_uses_email_value():
    assert _heuristic_value(
        {
            "tag": "input",
            "type": "text",
            "id": "emailControl",
            "label": "Email address",
        }
    ) == "test@example.com"


def test_password_context_with_email_still_uses_password_value():
    assert _heuristic_value(
        {
            "tag": "input",
            "type": "password",
            "id": "password",
            "label": "Password",
            "context": "Email Password Log in",
        }
    ) == "Passw0rd!23"


def test_simple_math_captcha_from_context():
    assert _heuristic_value(
        {
            "tag": "input",
            "type": "text",
            "id": "captchaControl",
            "placeholder": "Please enter the result of the CAPTCHA.",
            "context": "CAPTCHA: What is 7*2-5 ? Result Submit",
        }
    ) == "9"
    assert _simple_math_captcha_answer("image CAPTCHA") is None
    assert _simple_math_captcha_answer(
        "Comment Max. 160 characters CAPTCHA: What is ? Result"
    ) is None
