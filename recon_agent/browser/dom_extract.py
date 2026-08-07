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

  // ---- generic interactability + modal detection ------------------------
  // These checks intentionally use browser semantics and geometry only. They
  // must work across applications without relying on product-specific class
  // names, ids, or copy.
  const isVisible = (el) => {
    if (!el || el.nodeType !== 1 || !el.isConnected) return false;
    let node = el;
    while (node && node.nodeType === 1) {
      const style = window.getComputedStyle(node);
      if (
        style.display === "none" ||
        style.visibility === "hidden" ||
        style.visibility === "collapse" ||
        Number(style.opacity || "1") === 0 ||
        // A descendant may explicitly restore pointer-events:auto under a
        // pointer-events:none overlay wrapper (a common dialog pattern).
        (node === el && style.pointerEvents === "none")
      ) return false;
      node = node.parentElement;
    }
    const rect = el.getBoundingClientRect();
    return el.getClientRects().length > 0 && rect.width > 0 && rect.height > 0;
  };

  const isPointerReachable = (el) => {
    const rect = el.getBoundingClientRect();
    const points = [
      [rect.left + rect.width / 2, rect.top + rect.height / 2],
      [rect.left + rect.width * 0.25, rect.top + rect.height * 0.25],
      [rect.left + rect.width * 0.75, rect.top + rect.height * 0.75],
    ].filter(([x, y]) => (
      x >= 0 && x < window.innerWidth && y >= 0 && y < window.innerHeight
    ));
    // Playwright scrolls offscreen elements into view before clicking. There is
    // no meaningful current hit-test point until that scroll has happened.
    if (!points.length) return true;
    return points.some(([x, y]) => {
      const hit = document.elementFromPoint(x, y);
      return Boolean(hit && (hit === el || el.contains(hit)));
    });
  };

  const isEnabled = (el) => {
    if (!el || !isVisible(el)) return false;
    if (el.matches(":disabled") || el.getAttribute("aria-disabled") === "true") return false;
    if (el.closest("[inert], [aria-hidden='true']")) return false;
    // DOM visibility is not enough: drawers, backdrops, and nested overlays can
    // intercept pointer events without changing the covered control's ARIA or
    // CSS visibility. Match what a real Playwright click can actually reach.
    return isPointerReachable(el);
  };

  const zIndexOf = (el) => {
    const value = Number.parseInt(window.getComputedStyle(el).zIndex, 10);
    return Number.isFinite(value) ? value : 0;
  };

  // Z-index alone is insufficient when a browser top-layer element (popover,
  // modal dialog) covers a numerically higher-z surface. Prefer the candidate
  // that actually wins hit testing at one of its interior points.
  const isExposed = (el) => isPointerReachable(el);

  const viewportArea = Math.max(1, window.innerWidth * window.innerHeight);
  const centered = (rect) => {
    const cx = window.innerWidth / 2;
    const cy = window.innerHeight / 2;
    return rect.left <= cx && rect.right >= cx && rect.top <= cy && rect.bottom >= cy;
  };

  // Prefer standards-based dialogs. As a fallback, accept a fixed, elevated,
  // centered surface occupying a meaningful portion of the viewport and
  // containing an interactive control. This also covers custom modal systems.
  const semanticModals = Array.prototype.filter.call(
    // Some component libraries expose role=dialog while explicitly setting
    // aria-modal=false and rely on a separate backdrop for modality.
    document.querySelectorAll("dialog[open], [role='dialog'], [aria-modal='true']"),
    isVisible
  );
  const directVisualModals = semanticModals.length ? [] : Array.prototype.filter.call(
    document.querySelectorAll("body *"),
    (el) => {
      if (!isVisible(el)) return false;
      const style = window.getComputedStyle(el);
      if (style.position !== "fixed" || zIndexOf(el) <= 0) return false;
      const rect = el.getBoundingClientRect();
      const ratio = (rect.width * rect.height) / viewportArea;
      if (ratio < 0.03 || ratio > 0.90 || !centered(rect)) return false;
      return Boolean(el.querySelector(
        "button, input[type=button], input[type=submit], [role=button], a[href]"
      ));
    }
  );
  // Some libraries make the full-screen backdrop fixed and the actual dialog
  // a positioned child. Select the largest centered child below backdrop size.
  const overlaySurfaces = [];
  if (!semanticModals.length && !directVisualModals.length) {
    const overlays = Array.prototype.filter.call(
      document.querySelectorAll("body *"),
      (el) => {
        if (!isVisible(el) || window.getComputedStyle(el).position !== "fixed") return false;
        const rect = el.getBoundingClientRect();
        return (rect.width * rect.height) / viewportArea >= 0.90 && zIndexOf(el) > 0;
      }
    );
    for (const overlay of overlays) {
      const surfaces = Array.prototype.filter.call(overlay.querySelectorAll("*"), (el) => {
        if (!isVisible(el)) return false;
        const rect = el.getBoundingClientRect();
        const ratio = (rect.width * rect.height) / viewportArea;
        return ratio >= 0.03 && ratio < 0.90 && centered(rect) && Boolean(el.querySelector(
          "button, input[type=button], input[type=submit], [role=button], a[href]"
        ));
      });
      surfaces.sort((a, b) => {
        const ar = a.getBoundingClientRect();
        const br = b.getBoundingClientRect();
        return (br.width * br.height) - (ar.width * ar.height);
      });
      if (surfaces.length) overlaySurfaces.push(surfaces[0]);
    }
  }
  const visualModals = directVisualModals.length ? directVisualModals : overlaySurfaces;
  const usingSemanticModal = semanticModals.length > 0;
  const modalCandidates = usingSemanticModal ? semanticModals : visualModals;
  const activeModal = modalCandidates.sort((a, b) => {
    const exposureDiff = Number(isExposed(a)) - Number(isExposed(b));
    if (exposureDiff) return exposureDiff;
    const zDiff = zIndexOf(a) - zIndexOf(b);
    if (zDiff) return zDiff;
    return (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) ? -1 : 1;
  }).pop() || null;
  const modalSelector = activeModal ? generateSelector(activeModal) : "";
  const modalText = activeModal
    ? (activeModal.innerText || activeModal.textContent || "").replace(/\s+/g, " ").trim().slice(0, 240)
    : "";
  const activeModalInfo = activeModal ? {
    selector: modalSelector,
    signature: [
      modalSelector,
      activeModal.getAttribute("role") || activeModal.tagName.toLowerCase(),
      modalText,
    ].join("|").slice(0, 500),
    semantic: usingSemanticModal,
  } : null;
  const inActiveModal = (el) => Boolean(activeModal && activeModal.contains(el));

  const isModalCloseControl = (el) => {
    if (!inActiveModal(el)) return false;
    if (
      el.hasAttribute("data-dismiss") ||
      el.hasAttribute("data-close") ||
      el.getAttribute("formmethod") === "dialog"
    ) return true;
    const modalRect = activeModal.getBoundingClientRect();
    const rect = el.getBoundingClientRect();
    return (
      rect.width <= 72 && rect.height <= 72 &&
      rect.top <= modalRect.top + 96 && rect.right >= modalRect.right - 112
    );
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
    const href =
      a.getAttribute("href") ||
      a.getAttribute("data-href") ||
      a.getAttribute("router-link") ||
      a.getAttribute("routerlink") ||
      a.getAttribute("data-to") ||
      "";
    let isContentAnchor = false;
    let isCrossDocumentAnchor = false;
    let documentHref = "";
    try {
      const resolved = new URL(href, location.href);
      const current = new URL(location.href);
      const sameDocument =
        resolved.origin === current.origin &&
        resolved.pathname === current.pathname &&
        resolved.search === current.search;
      const routerHash = resolved.hash.startsWith("#/") || resolved.hash.startsWith("#!");
      if (resolved.hash && !routerHash) {
        let target = "";
        try { target = decodeURIComponent(resolved.hash.slice(1)); } catch (e) {
          target = resolved.hash.slice(1);
        }
        const targetExists = Boolean(
          target && (
            document.getElementById(target) ||
            document.getElementsByName(target).length
          )
        );
        isContentAnchor = sameDocument && (!target || target === "top" || targetExists);
        isCrossDocumentAnchor = !sameDocument;
        if (isCrossDocumentAnchor) {
          resolved.hash = "";
          documentHref = resolved.href;
        }
      }
    } catch (e) {
      /* malformed/custom router href; leave it for Python's URL filter */
    }
    return {
      href: href,
      text: (a.textContent || "").trim().slice(0, 200),
      attrs: attrs,
      selector: generateSelector(a),
      visible: isVisible(a),
      enabled: isEnabled(a),
      in_active_modal: inActiveModal(a),
      is_content_anchor: isContentAnchor,
      is_cross_document_anchor: isCrossDocumentAnchor,
      document_href: documentHref,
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
      visible: isVisible(f),
      enabled: isEnabled(f),
      in_active_modal: inActiveModal(f),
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
    const buttonText = (b.textContent || b.value || "").trim().slice(0, 200);
    const submitsForm = Boolean(b.closest("form") || b.getAttribute("form")) && (
      (tag === "button" && (!declaredType || declaredType === "submit")) ||
      (tag === "input" && (declaredType === "submit" || declaredType === "image"))
    );
    // Credential fields are a language-independent authentication signal.
    // OAuth-only controls have no such signal, but safe mode treats otherwise
    // unclassified buttons as observe-only by default.
    const authSurface = b.closest("form, dialog, [role='dialog'], [aria-modal='true']");
    const isAuthAction = Boolean(
      authSurface &&
      authSurface.querySelector(
        "input[type='password'], input[autocomplete='current-password'], " +
        "input[autocomplete='one-time-code']"
      )
    );
    const role = (b.getAttribute("role") || "").toLowerCase();
    const isNavigationControl = Boolean(
      role === "tab" ||
      b.hasAttribute("aria-controls") ||
      b.hasAttribute("aria-expanded") ||
      b.hasAttribute("popovertarget")
    );
    return {
      text: buttonText,
      type: (declaredType || tag).toLowerCase(),
      onclick: b.getAttribute("onclick") || "",
      selector: generateSelector(b),
      aria: b.getAttribute("aria-label") || "",
      submits_form: submitsForm,
      global_control: Boolean(b.closest("nav, header, footer")),
      is_auth_action: isAuthAction,
      is_navigation_control: isNavigationControl,
      visible: isVisible(b),
      enabled: isEnabled(b),
      in_active_modal: inActiveModal(b),
      is_modal_close: isModalCloseControl(b),
    };
  });

  // ---- standalone inputs (not necessarily inside a <form>) ---------------
  const inputEls = document.querySelectorAll("input, select, textarea");
  const inputs = Array.prototype.map.call(inputEls, (el) => {
    const field = describeField(el);
    field.selector = generateSelector(el);
    field.visible = isVisible(el);
    field.enabled = isEnabled(el);
    field.in_active_modal = inActiveModal(el);
    return field;
  });

  // ---- cheap endpoint scrape: URL-valued data attributes -----------------
  // Inline scripts are analyzed separately with request-call and learned-
  // namespace evidence. Here we inspect every data-* attribute structurally,
  // without assigning endpoint meaning to a fixed attribute or route name.
  const endpointSet = new Set();
  const dataEls = document.querySelectorAll("*");
  Array.prototype.forEach.call(dataEls, (el) => {
    Array.prototype.forEach.call(el.attributes || [], (attribute) => {
      if (!attribute.name.startsWith("data-")) return;
      const value = (attribute.value || "").trim();
      if (/^(?:\/[^/]|https?:\/\/)[^\s]*$/i.test(value)) endpointSet.add(value);
    });
  });

  return {
    links: links,
    forms: forms,
    buttons: buttons,
    inputs: inputs,
    api_endpoints: Array.from(endpointSet),
    active_modal: activeModalInfo,
    auth_surface: Array.prototype.some.call(
      document.querySelectorAll(
        "input[type='password'], input[autocomplete='current-password'], " +
        "input[autocomplete='one-time-code']"
      ),
      isVisible
    ),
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
        "active_modal": result.get("active_modal"),
        "auth_surface": bool(result.get("auth_surface")),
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
