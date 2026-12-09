// init_scripts.js — injected via page.add_init_script BEFORE document load.
//
// Purpose (plan §6.2): give the crawler a passive, in-page record of two things
// that page.on("request"/"response") cannot fully see:
//   - client-side route changes (history.pushState/replaceState/popstate/hashchange)
//   - the *call sites* of fetch/XHR/WebSocket (supplement to the network listener)
//
// Everything is parked on window.__recon = {routes: [], calls: []}. The Python
// side reads it back with page.evaluate(() => window.__recon) after each
// interaction. This is a SUPPLEMENT, not the primary network capture — most
// requests are already caught by collectors.py, so keep payloads cheap and let
// dedup happen on the Python side.
//
// Idempotent by design: a page may re-inject (SPA soft-navigation, multiple
// add_init_script calls), so we guard with window.__reconInstalled and never
// wrap an already-wrapped function twice.

(() => {
  // ---- single-install guard ------------------------------------------------
  // If we have already hooked this realm, do nothing. Re-running must be safe.
  if (window.__reconInstalled) {
    return;
  }
  window.__reconInstalled = true;

  // Shared sink. Created once; never replaced (other code may already hold it).
  if (!window.__recon) {
    window.__recon = { routes: [], calls: [] };
  }
  const recon = window.__recon;

  // Defensive push helpers: an overflowing array is useless and leaks memory on
  // long crawls, so cap each channel and silently drop once full.
  const MAX = 5000;
  const pushRoute = (entry) => {
    try {
      if (recon.routes.length < MAX) recon.routes.push(entry);
    } catch (e) {
      /* never let instrumentation break the page */
    }
  };
  const pushCall = (entry) => {
    try {
      if (entry.url && recon.calls.length < MAX) {
        entry.url = new URL(entry.url, document.baseURI).href;
        recon.calls.push(entry);
      }
    } catch (e) {
      /* swallow */
    }
  };

  // ---- history / route hooks ----------------------------------------------
  // pushState/replaceState are the SPA navigation primitives; popstate and
  // hashchange cover back/forward and hash-routing. Each emits {type, path}.
  const recordRoute = (type) => {
    pushRoute({ type: type, path: location.pathname + location.search + location.hash });
  };

  const wrapHistory = (name, type) => {
    const orig = history[name];
    // Only wrap a real, un-wrapped function once.
    if (typeof orig === "function" && !orig.__reconWrapped) {
      const wrapped = function (...args) {
        const result = orig.apply(this, args);
        // The new URL is arg[2] when present; otherwise read it back live.
        recordRoute(type);
        return result;
      };
      wrapped.__reconWrapped = true;
      history[name] = wrapped;
    }
  };

  wrapHistory("pushState", "pushState");
  wrapHistory("replaceState", "replaceState");

  window.addEventListener("popstate", () => recordRoute("popstate"));
  window.addEventListener("hashchange", () => recordRoute("hashchange"));

  // ---- fetch hook ----------------------------------------------------------
  // Supplement page.on("request"): capture method + resolved URL at the call
  // site. We do NOT read/clone the body (cost, and it can consume the stream).
  if (typeof window.fetch === "function" && !window.fetch.__reconWrapped) {
    const origFetch = window.fetch;
    const wrappedFetch = function (input, init) {
      try {
        let url = "";
        let method = "GET";
        if (typeof input === "string") {
          url = input;
        } else if (input instanceof URL) {
          url = input.href;
        } else if (input && typeof input.url === "string") {
          // Request object
          url = input.url;
          if (input.method) method = input.method;
        }
        if (init && init.method) method = init.method;
        pushCall({ type: "fetch", method: String(method).toUpperCase(), url: url });
      } catch (e) {
        /* swallow */
      }
      return origFetch.apply(this, arguments);
    };
    wrappedFetch.__reconWrapped = true;
    window.fetch = wrappedFetch;
  }

  // ---- sendBeacon hook -----------------------------------------------------
  // Beacon requests are commonly reported as a generic "other" resource type,
  // so record their call site explicitly instead of broadening the network
  // collector to every noisy browser-internal request.
  if (navigator.sendBeacon && !navigator.sendBeacon.__reconWrapped) {
    const origBeacon = navigator.sendBeacon.bind(navigator);
    const wrappedBeacon = function (url, data) {
      try {
        pushCall({ type: "beacon", method: "POST", url: url || "" });
      } catch (e) {
        /* swallow */
      }
      return origBeacon(url, data);
    };
    wrappedBeacon.__reconWrapped = true;
    navigator.sendBeacon = wrappedBeacon;
  }

  // ---- XMLHttpRequest hook -------------------------------------------------
  // Stash method+url at open() time, emit at send() time so the entry is
  // recorded once per request (mirrors how the network listener sees it).
  if (window.XMLHttpRequest && window.XMLHttpRequest.prototype) {
    const proto = window.XMLHttpRequest.prototype;
    if (typeof proto.open === "function" && !proto.open.__reconWrapped) {
      const origOpen = proto.open;
      const wrappedOpen = function (method, url) {
        try {
          this.__reconMethod = String(method || "GET").toUpperCase();
          this.__reconUrl = url || "";
        } catch (e) {
          /* swallow */
        }
        return origOpen.apply(this, arguments);
      };
      wrappedOpen.__reconWrapped = true;
      proto.open = wrappedOpen;
    }
    if (typeof proto.send === "function" && !proto.send.__reconWrapped) {
      const origSend = proto.send;
      const wrappedSend = function () {
        try {
          pushCall({
            type: "xhr",
            method: this.__reconMethod || "GET",
            url: this.__reconUrl || "",
          });
        } catch (e) {
          /* swallow */
        }
        return origSend.apply(this, arguments);
      };
      wrappedSend.__reconWrapped = true;
      proto.send = wrappedSend;
    }
  }

  // ---- WebSocket hook ------------------------------------------------------
  // Wrap the constructor so each new socket is recorded. WebSocket has no HTTP
  // method, so we tag it "WS" for a uniform {type, method, url} shape.
  if (typeof window.WebSocket === "function" && !window.WebSocket.__reconWrapped) {
    const OrigWS = window.WebSocket;
    const WrappedWS = function (url, protocols) {
      try {
        pushCall({ type: "websocket", method: "WS", url: url || "" });
      } catch (e) {
        /* swallow */
      }
      // Preserve construct semantics (one or two args).
      return protocols === undefined
        ? new OrigWS(url)
        : new OrigWS(url, protocols);
    };
    WrappedWS.__reconWrapped = true;
    // Keep the prototype chain + static constants (OPEN, CLOSED, ...) intact.
    WrappedWS.prototype = OrigWS.prototype;
    try {
      WrappedWS.CONNECTING = OrigWS.CONNECTING;
      WrappedWS.OPEN = OrigWS.OPEN;
      WrappedWS.CLOSING = OrigWS.CLOSING;
      WrappedWS.CLOSED = OrigWS.CLOSED;
    } catch (e) {
      /* swallow */
    }
    window.WebSocket = WrappedWS;
  }

  // Record the initial route so the first state is in the timeline too.
  recordRoute("initial");
})();
