"""DOM extraction — one cheap `page.evaluate` pass, zero LLM tokens (plan §6.3).

Two pieces:

  - DOM_EXTRACT_JS: a single JS arrow-function *expression* (so it can be passed
    straight to `page.evaluate`). It walks the live DOM once and returns
    {links, forms, buttons, inputs, api_endpoints}. A `generateSelector` helper
    produces a stable CSS selector for every interactive element, so the SPA
    navigator can re-locate it after the DOM mutates.

  - parse_forms(): turns the raw `forms` dicts coming back from the JS into the
    typed FormSpec model. side_effect is left at the model default ("unknown");
    agent/gating.py decides idempotent-vs-mutating later.

The JS deliberately collects *structure*, never raw HTML/text dumps — the LLM
(when used at all) is fed distilled data downstream, never this blob.
"""

from __future__ import annotations

from urllib.parse import urljoin

from ..store.models import FormSpec

# ---------------------------------------------------------------------------
# The DOM extractor, as a JS arrow-function source string.
#
# Shape returned to Python:
#   links:         [{href, text, attrs}]
#   forms:         [{action, method, id, fields:[{tag,type,name,id,placeholder,
#                    required, options?}]}]
#   buttons:       [{text, type, onclick, selector, aria}]
#   inputs:        [{tag,type,name,id,placeholder,required,selector, options?}]
#   api_endpoints: [str]   (from inline <script> text + data-* attributes)
#
# generateSelector(el): prefers a #id; else builds an :nth-of-type path up to a
# stable ancestor (id or body). Good enough to re-click after re-render.
# ---------------------------------------------------------------------------
DOM_EXTRACT_JS = r"""
() => {
  // ---- stable selector helper -------------------------------------------
  // Prefer an id (escaped for CSS). Otherwise climb to the nearest id-bearing
  // ancestor (or <body>), recording :nth-of-type along the way so the path is
  // unambiguous even with repeated tags.
  const cssEscape = (s) =>
    (window.CSS && CSS.escape) ? CSS.escape(s) : String(s).replace(/([^\w-])/g, "\\$1");

  const generateSelector = (el) => {
    if (!el || el.nodeType !== 1) return "";
    if (el.id) return "#" + cssEscape(el.id);
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && node !== document.body) {
      let part = node.tagName.toLowerCase();
      if (node.id) {
        // An id anchors the rest of the path; stop here.
        parts.unshift("#" + cssEscape(node.id));
        node = null;
        break;
      }
      const parent = node.parentNode;
      if (parent) {
        const siblings = Array.prototype.filter.call(
          parent.children,
          (c) => c.tagName === node.tagName
        );
        if (siblings.length > 1) {
          const idx = siblings.indexOf(node) + 1;
          part += ":nth-of-type(" + idx + ")";
        }
      }
      parts.unshift(part);
      node = parent;
    }
    return parts.join(" > ");
  };

  // ---- shared field descriptor for inputs/selects/textareas -------------
  const describeField = (el) => {
    const tag = el.tagName.toLowerCase();
    const field = {
      tag: tag,
      type: (el.getAttribute("type") || (tag === "select" ? "select" : tag)).toLowerCase(),
      name: el.getAttribute("name") || "",
      id: el.id || "",
      placeholder: el.getAttribute("placeholder") || "",
      required: el.hasAttribute("required"),
      value: el.getAttribute("value") || "",
      checked: Boolean(el.checked),
    };
    if (tag === "select") {
      // Capture option values so the heuristic filler can pick the first one.
      field.options = Array.prototype.map.call(el.options, (o) => o.value);
    }
    return field;
  };

  // ---- links: anchors + SPA router-links --------------------------------
  const linkEls = document.querySelectorAll(
    "a[href], [router-link], [routerlink], [data-href], [data-to]"
  );
  const links = Array.prototype.map.call(linkEls, (a) => {
    const attrs = {};
    for (const at of a.attributes) attrs[at.name] = at.value;
    return {
      href:
        a.getAttribute("href") ||
        a.getAttribute("data-href") ||
        a.getAttribute("router-link") ||
        a.getAttribute("routerlink") ||
        a.getAttribute("data-to") ||
        "",
      text: (a.textContent || "").trim().slice(0, 200),
      attrs: attrs,
    };
  });

  // ---- forms ------------------------------------------------------------
  const forms = Array.prototype.map.call(document.querySelectorAll("form"), (f) => {
    const fieldEls = f.querySelectorAll("input, select, textarea");
    return {
      action: f.getAttribute("action") || "",
      method: (f.getAttribute("method") || "get").toLowerCase(),
      id: f.id || "",
      selector: generateSelector(f),
      fields: Array.prototype.map.call(fieldEls, describeField),
    };
  });

  // ---- buttons + button-like elements -----------------------------------
  const buttonEls = document.querySelectorAll(
    "button, input[type=button], input[type=submit], [role=button], [onclick]"
  );
  const buttons = Array.prototype.map.call(buttonEls, (b) => {
    const tag = b.tagName.toLowerCase();
    const declaredType = (b.getAttribute("type") || "").toLowerCase();
    const submitsForm = Boolean(b.closest("form") || b.getAttribute("form")) && (
      (tag === "button" && (!declaredType || declaredType === "submit")) ||
      (tag === "input" && (declaredType === "submit" || declaredType === "image"))
    );
    return {
      text: (b.textContent || b.value || "").trim().slice(0, 200),
      type: (declaredType || tag).toLowerCase(),
      onclick: b.getAttribute("onclick") || "",
      selector: generateSelector(b),
      aria: b.getAttribute("aria-label") || "",
      submits_form: submitsForm,
      global_control: Boolean(b.closest("nav, header")),
    };
  });

  // ---- standalone inputs (not necessarily inside a <form>) ---------------
  const inputEls = document.querySelectorAll("input, select, textarea");
  const inputs = Array.prototype.map.call(inputEls, (el) => {
    const field = describeField(el);
    field.selector = generateSelector(el);
    return field;
  });

  // ---- cheap api-endpoint scrape: inline scripts + data-* attrs ----------
  // Just a first-pass regex over inline <script> text and url-ish data
  // attributes; the heavy JS-bundle extraction lives in agent/js_extractor.py.
  const endpointSet = new Set();
  const PATH_RE = /["'`](\/(?:api|v\d+|graphql|rest|ajax)[\w\-./{}:]*)["'`]/g;
  const scripts = document.querySelectorAll("script:not([src])");
  Array.prototype.forEach.call(scripts, (s) => {
    const txt = s.textContent || "";
    let m;
    while ((m = PATH_RE.exec(txt)) !== null) {
      endpointSet.add(m[1]);
    }
  });
  // data-url / data-href / data-action / data-endpoint attributes anywhere.
  const dataEls = document.querySelectorAll(
    "[data-url], [data-href], [data-action], [data-endpoint], [data-api]"
  );
  Array.prototype.forEach.call(dataEls, (el) => {
    ["data-url", "data-href", "data-action", "data-endpoint", "data-api"].forEach((k) => {
      const v = el.getAttribute(k);
      if (v && (v.indexOf("/") === 0 || v.indexOf("http") === 0)) endpointSet.add(v);
    });
  });

  return {
    links: links,
    forms: forms,
    buttons: buttons,
    inputs: inputs,
    api_endpoints: Array.from(endpointSet),
  };
}
"""


async def extract_interactions(page) -> dict:
    """Run the single-pass DOM extractor inside the page and return its result.

    `page` is a Playwright Page. The returned dict has the keys
    {links, forms, buttons, inputs, api_endpoints}; on the rare chance the
    evaluate fails (detached frame, navigation mid-call) we degrade to an empty
    shape rather than crash the crawl.
    """
    try:
        result = await page.evaluate(DOM_EXTRACT_JS)
    except Exception:
        # A page tearing down under us shouldn't kill the whole crawl.
        result = {}
    # Guarantee the contract shape even if the page returned something odd.
    return {
        "links": result.get("links", []),
        "forms": result.get("forms", []),
        "buttons": result.get("buttons", []),
        "inputs": result.get("inputs", []),
        "api_endpoints": result.get("api_endpoints", []),
    }


def parse_forms(raw: dict, action_base: str = "") -> list[FormSpec]:
    """Convert the raw `forms` blob from DOM_EXTRACT_JS into FormSpec objects.

    - `action` is resolved against `action_base` (the page URL) so relative and
      empty actions become the actual absolute submission URL.
    - side_effect is intentionally left at the model default ("unknown");
      agent/gating.classify_side_effect sets it later.
    - ui_selector comes from the JS `selector`, else the form id, else an
      index-based fallback so every form is still locatable.
    """
    forms_raw = raw.get("forms", []) if raw else []
    specs: list[FormSpec] = []
    for index, fr in enumerate(forms_raw):
        action = fr.get("action", "") or ""
        # HTML forms with no action submit to the current document. Resolve that
        # explicitly so structurally-identical forms on two routes do not merge.
        if action_base:
            from urllib.parse import urldefrag

            action = urldefrag(urljoin(action_base, action))[0]

        # Prefer the JS-generated selector; fall back to an id selector, then
        # to a positional :nth-of-type so the form is always re-locatable.
        selector = fr.get("selector", "") or ""
        if not selector:
            form_id = fr.get("id", "") or ""
            if form_id:
                selector = f"#{form_id}"
            else:
                selector = f"form:nth-of-type({index + 1})"

        specs.append(
            FormSpec(
                action=action,
                method=(fr.get("method", "get") or "get").lower(),
                fields=list(fr.get("fields", []) or []),
                ui_selector=selector,
            )
        )
    return specs
