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

SPA support: many modern frameworks (Angular, React, Vue) build forms without a
<form> tag — they use component wrappers, divs, or mat-card containers holding
inputs + a submit button. The extractor detects these "virtual forms" by finding
clusters of visible inputs that share a common ancestor with a submit-like
button, so Juice Shop / Angular Material / etc. are handled correctly.
"""

from __future__ import annotations

from urllib.parse import urljoin

from ..store.models import FormSpec

# ---------------------------------------------------------------------------
# The DOM extractor, as a JS arrow-function source string.
#
# Shape returned to Python:
#   links:         [{href, text, attrs, selector, location, visible}]
#   forms:         [{action, method, id, selector, submit_selector,
#                    fields:[{tag,type,name,id,placeholder,label,context,
#                             role,required,disabled,value,selector,visible,
#                             options?}]}]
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

  // ---- visibility check --------------------------------------------------
  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" ||
        Number(style.opacity) === 0) return false;
    const box = el.getBoundingClientRect();
    return box.width > 0 && box.height > 0;
  };

  // ---- shell location classification ------------------------------------
  const sidebarContainerSelector = [
    "mat-sidenav",
    ".sidebar",
    ".side-nav",
    ".sidenav",
    ".fixed-sidebar-left",
    ".moove-sidebar",
    ".moove-sidebar-scroll",
    "[id*=sidebar i]",
    "[class*=sidebar i]",
    "[data-region=drawer]"
  ].join(",");
  const navContainerSelector = [
    sidebarContainerSelector,
    "nav",
    "[role=navigation]",
    ".nav",
    ".navigation"
  ].join(",");
  const chromeContainerSelector = [
    "header",
    "footer",
    "mat-toolbar",
    ".mat-toolbar",
    ".navbar",
    "[role=banner]"
  ].join(",");
  const elementLocation = (el) => {
    if (el.closest(sidebarContainerSelector)) return "sidebar";
    if (el.closest(navContainerSelector)) return "nav";
    if (el.closest(chromeContainerSelector)) return "chrome";
    return "content";
  };

  // ---- label detection for a field element -------------------------------
  const getLabel = (el) => {
    // 1. explicit <label for="...">
    if (el.id) {
      const lbl = document.querySelector("label[for=" + JSON.stringify(el.id) + "]");
      if (lbl) return (lbl.textContent || "").trim().slice(0, 200);
    }
    // 2. wrapping <label>
    const wrap = el.closest("label");
    if (wrap) return (wrap.textContent || "").trim().slice(0, 200);
    // 3. aria-label / aria-labelledby
    const aria = el.getAttribute("aria-label");
    if (aria) return aria.trim();
    const ariaBy = el.getAttribute("aria-labelledby");
    if (ariaBy) {
      const ref = document.getElementById(ariaBy);
      if (ref) return (ref.textContent || "").trim().slice(0, 200);
    }
    // 4. Angular Material: mat-label sibling or parent mat-form-field
    const matField = el.closest("mat-form-field, .mat-form-field, .mat-mdc-form-field");
    if (matField) {
      const matLabel = matField.querySelector("mat-label, .mat-label, .mat-mdc-floating-label, label");
      if (matLabel) return (matLabel.textContent || "").trim().slice(0, 200);
    }
    // 5. preceding sibling text (common pattern: "Email: <input>")
    const prev = el.previousElementSibling;
    if (prev && (prev.tagName === "LABEL" || prev.tagName === "SPAN" || prev.tagName === "MAT-LABEL")) {
      return (prev.textContent || "").trim().slice(0, 100);
    }
    return "";
  };

  // ---- context: nearby text giving semantic clues -----------------------
  const getContext = (el) => {
    // Grab visible text from the nearest "form-like" container.
    const container = el.closest(
      "form, mat-card, .mat-card, .mat-mdc-card, [role=form], [role=dialog]," +
      ".form-group, .form-container, .login-form, .register-form," +
      "mat-dialog-container, .mat-dialog-container"
    ) || el.parentElement;
    if (!container) return "";
    return (container.textContent || "").replace(/\s+/g, " ").trim().slice(0, 300);
  };

  // ---- rich field descriptor (SPA-aware) --------------------------------
  const describeField = (el) => {
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute("role") || "";
    const field = {
      tag: tag,
      type: (el.getAttribute("type") || (tag === "select" ? "select" :
             tag === "mat-select" ? "select" : tag)).toLowerCase(),
      name: el.getAttribute("name") || "",
      id: el.id || "",
      placeholder: el.getAttribute("placeholder") || "",
      label: getLabel(el),
      context: getContext(el),
      role: role,
      required: el.hasAttribute("required") ||
                el.getAttribute("aria-required") === "true" ||
                el.getAttribute("required") === "true",
      disabled: el.disabled || el.hasAttribute("disabled") ||
                el.getAttribute("aria-disabled") === "true",
      value: (el.value || "").slice(0, 200),
      selector: generateSelector(el),
      visible: isVisible(el),
    };
    if (tag === "select") {
      field.options = Array.prototype.map.call(el.options, (o) => o.value);
    }
    if (tag === "mat-select" || role === "combobox" || role === "listbox") {
      // Angular Material select: grab mat-option values if the overlay is open,
      // otherwise just note it's a select-like control.
      field.type = "select";
      const opts = el.querySelectorAll("mat-option, [role=option]");
      if (opts.length) {
        field.options = Array.prototype.map.call(opts, (o) =>
          o.getAttribute("value") || (o.textContent || "").trim()
        );
      }
    }
    return field;
  };

  // ---- find the submit button for a container ---------------------------
  const findSubmitButton = (container) => {
    // Explicit submit buttons first
    const submitSels = [
      "button[type=submit]",
      "input[type=submit]",
      "[id*=submit i]", "[id*=Submit]",
      "[id*=login i]", "[id*=Login]",
      "[id*=register i]", "[id*=Register]",
      "[id*=save i]", "[id*=Save]",
      "[id*=send i]", "[id*=Send]",
      "button[type=button]",
      "button:not([type])",
      "[role=button]",
    ];
    for (const sel of submitSels) {
      const candidates = container.querySelectorAll(sel);
      for (const btn of candidates) {
        if (isVisible(btn)) return btn;
      }
    }
    return null;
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
      selector: generateSelector(a),
      location: elementLocation(a),
      visible: isVisible(a),
    };
  });

  // ---- forms (native <form> + SPA virtual forms) ------------------------
  const forms = [];
  const claimedInputs = new Set();  // inputs already inside a detected form

  // --- pass 1: native <form> elements ------------------------------------
  for (const f of document.querySelectorAll("form")) {
    const fieldEls = f.querySelectorAll(
      "input, select, textarea, mat-select, [role=combobox], [role=listbox], [contenteditable=true]"
    );
    const fields = [];
    for (const el of fieldEls) {
      fields.push(describeField(el));
      claimedInputs.add(el);
    }
    const submitBtn = findSubmitButton(f);
    forms.push({
      action: f.getAttribute("action") || "",
      method: (f.getAttribute("method") || "get").toLowerCase(),
      id: f.id || "",
      selector: generateSelector(f),
      submit_selector: submitBtn ? generateSelector(submitBtn) : "",
      fields: fields,
    });
  }

  // --- pass 2: virtual forms (SPA containers with inputs + submit) -------
  // Find visible inputs NOT inside a <form>, then climb to the nearest
  // "form-like" container and see if it has a submit button.
  const allInputs = document.querySelectorAll(
    "input, select, textarea, mat-select, [role=combobox], [role=listbox], [contenteditable=true]"
  );
  const orphanInputs = [];
  for (const el of allInputs) {
    if (claimedInputs.has(el)) continue;
    if (el.closest("form")) continue;  // inside a <form> we already processed
    const ftype = (el.getAttribute("type") || "").toLowerCase();
    if (ftype === "hidden") continue;
    if (!isVisible(el)) continue;
    orphanInputs.push(el);
  }

  // Group orphan inputs by their nearest "form-like" ancestor.
  const containerSelectors = [
    "mat-card", ".mat-card", ".mat-mdc-card",
    "[role=form]", "[role=dialog]",
    "mat-dialog-container", ".mat-dialog-container", ".mat-mdc-dialog-container",
    ".form-container", ".login-container", ".register-container",
    ".card", ".panel", ".modal-body",
    "section", "article", "main",
  ].join(",");

  const containerGroups = new Map();
  for (const inp of orphanInputs) {
    // Climb to the nearest form-like container; stop at body.
    let container = inp.closest(containerSelectors);
    if (!container || container === document.body) {
      // Fallback: walk up to a container that has at least one button-like child.
      let node = inp.parentElement;
      while (node && node !== document.body) {
        const hasBtn = node.querySelector(
          "button, input[type=submit], input[type=button], [role=button]"
        );
        if (hasBtn) { container = node; break; }
        node = node.parentElement;
      }
    }
    if (!container || container === document.body) continue;

    const key = generateSelector(container);
    if (!key) continue;
    if (!containerGroups.has(key)) {
      containerGroups.set(key, { container, inputs: [] });
    }
    containerGroups.get(key).inputs.push(inp);
  }

  // Build a virtual form from each container that has inputs + a submit button.
  for (const [key, group] of containerGroups) {
    const { container, inputs: groupInputs } = group;
    const submitBtn = findSubmitButton(container);
    // A virtual form must have at least one *text-entry* input — an <input>,
    // <textarea>, or similar control a user would type into.  A lone
    // <mat-select> / combobox (e.g. a paginator page-size picker) does NOT
    // qualify as a form — it's just a standalone selector widget.
    const textEntryTags = new Set(["input", "textarea"]);
    const textEntryTypes = new Set([
      "text","email","password","search","number","tel","url","date",
      "datetime-local","month","week","time","color",
    ]);
    const hasTextEntry = groupInputs.some((el) => {
      const tag = el.tagName.toLowerCase();
      if (tag === "textarea") return true;
      if (tag === "input") {
        const t = (el.getAttribute("type") || "text").toLowerCase();
        return textEntryTypes.has(t);
      }
      return false;
    });
    if (!hasTextEntry) continue;

    const fields = groupInputs.map(describeField);
    for (const el of groupInputs) claimedInputs.add(el);

    forms.push({
      action: "",          // virtual forms have no action attr; use page URL
      method: "post",      // virtual forms typically POST via XHR
      id: container.id || "",
      selector: key,
      submit_selector: submitBtn ? generateSelector(submitBtn) : "",
      fields: fields,
    });
  }

  // ---- buttons + button-like + SPA interactive elements ------------------
  // Beyond standard <button> / [role=button], SPA frameworks use many custom
  // clickable elements: Angular Material expansion panel headers, chips, tabs,
  // menu triggers, icon-buttons, etc.  We collect them all so the crawler can
  // click into content that hides behind accordion panels, tabs, and filters.
  const buttonEls = document.querySelectorAll(
    "button, input[type=button], input[type=submit], [role=button], [onclick]," +
    // Angular Material interactive widgets
    "mat-expansion-panel-header, [role=tab], mat-chip, mat-chip-option," +
    "mat-list-item[role=listitem], mat-list-option, mat-select, [role=combobox]," +
    // Generic clickable patterns used by many frameworks
    "[tabindex='0']:not(input):not(select):not(textarea)," +
    "[role=menuitem], [role=treeitem], [role=switch], [role=checkbox]," +
    // Commonly clickable anchors without href (SPA pseudo-links)
    "a:not([href]), a[href=''], a[href='#'], a[href='javascript:void(0)']"
  );
  // Classify each button as "nav" (global shell: navbar, sidebar, footer) or
  // "content" (page-specific). The crawler can use this to re-click content
  // buttons when visiting a new route while skipping redundant nav clicks.
  const buttons = [];
  const seenBtnSels = new Set();
  for (const b of buttonEls) {
    if (!isVisible(b)) continue;
    const sel = generateSelector(b);
    if (!sel || seenBtnSels.has(sel)) continue;
    seenBtnSels.add(sel);
    const location = elementLocation(b) === "content" ? "content" : "nav";
    buttons.push({
      text: (b.textContent || b.value || "").trim().slice(0, 200),
      type: (b.getAttribute("type") || b.tagName.toLowerCase()).toLowerCase(),
      onclick: b.getAttribute("onclick") || "",
      selector: sel,
      aria: b.getAttribute("aria-label") || "",
      location: location,
    });
  }

  // ---- standalone inputs (not necessarily inside a <form>) ---------------
  const inputEls = document.querySelectorAll("input, select, textarea");
  const inputs = Array.prototype.map.call(inputEls, (el) => {
    const field = describeField(el);
    return field;
  });

  // ---- cheap api-endpoint scrape: inline scripts + data-* attrs ----------
  const endpointSet = new Set();
  const PATH_RE = /["'`](\/(?:api|v\d+|graphql|rest|ajax)[\w\-./{}:]*)["`']/g;
  const scripts = document.querySelectorAll("script:not([src])");
  Array.prototype.forEach.call(scripts, (s) => {
    const txt = s.textContent || "";
    let m;
    while ((m = PATH_RE.exec(txt)) !== null) {
      endpointSet.add(m[1]);
    }
  });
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

    - `action` is resolved against `action_base` (the page URL) so relative form
      actions become absolute; an empty action defaults to the page URL (the
      form submits to itself, common for SPA virtual forms).
    - side_effect is intentionally left at the model default ("unknown");
      agent/gating.classify_side_effect sets it later.
    - ui_selector comes from the JS `selector`, else the form id, else an
      index-based fallback so every form is still locatable.
    - submit_selector is passed through from the JS if available.
    """
    forms_raw = raw.get("forms", []) if raw else []
    specs: list[FormSpec] = []
    for index, fr in enumerate(forms_raw):
        action = fr.get("action", "") or ""
        # Resolve relative actions against the page base when we have one.
        # For virtual forms (no action attr), use the page URL itself.
        if action and action_base:
            action = urljoin(action_base, action)
        elif not action and action_base:
            action = action_base

        # Prefer the JS-generated selector; fall back to an id selector, then
        # to a positional :nth-of-type so the form is always re-locatable.
        selector = fr.get("selector", "") or ""
        if not selector:
            form_id = fr.get("id", "") or ""
            if form_id:
                selector = f"#{form_id}"
            else:
                selector = f"form:nth-of-type({index + 1})"

        submit_selector = fr.get("submit_selector", "") or ""

        specs.append(
            FormSpec(
                action=action,
                method=(fr.get("method", "get") or "get").lower(),
                fields=list(fr.get("fields", []) or []),
                ui_selector=selector,
                submit_selector=submit_selector,
            )
        )
    return specs
