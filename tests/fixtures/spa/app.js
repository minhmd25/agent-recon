// Minimal hash-routing SPA that makes XHR/fetch calls per route, so the recon
// crawler has dynamic endpoints to discover (not visible in the static HTML).

function render(route) {
  const app = document.getElementById("app");
  app.innerHTML = "<h1>" + route + "</h1>";

  if (route.startsWith("#/dashboard")) {
    fetch("/api/v1/dashboard/stats");
    fetch("/graphql", {
      method: "POST",
      headers: {"content-type": "application/json"},
      body: JSON.stringify({
        operationName: "DashboardSummary",
        query: "query DashboardSummary { dashboard { total } }"
      })
    });
    fetch("/graphql", {
      method: "POST",
      headers: {"content-type": "application/json"},
      body: JSON.stringify({
        operationName: "RecentActivity",
        query: "query RecentActivity { activity { id } }"
      })
    });
    const events = new EventSource("/api/events");
    events.onerror = () => events.close();
    const xhr = new XMLHttpRequest();
    xhr.open("GET", "/api/v1/notifications");
    xhr.send();
    app.innerHTML += '<form id="search" action="/api/v1/search" method="get">' +
      '<input name="q" type="search" placeholder="search" />' +
      '<button type="submit">Search</button></form>';
    app.innerHTML += '<button id="route-action" aria-expanded="false">Route Action</button>';
    document.getElementById("route-action").addEventListener("click", () => {
      fetch("/api/route/dashboard");
    });
  } else if (route.startsWith("#/users")) {
    fetch("/api/v1/users?page=1");
    fetch("/api/v1/users/42");        // id -> should template to {id}
    fetch("/api/v1/users/99");
    app.innerHTML +=
      '<form id="invite" action="/api/v1/users/invite" method="post">' +
      '<input name="email" type="email" required />' +
      '<input name="role" />' +
      '<button type="submit">Invite</button></form>';
    app.innerHTML +=
      '<form id="preferences" action="/api/v1/users/preferences" method="post">' +
      '<input name="active" type="checkbox" required />' +
      '<select name="access" required><option value="">Choose</option>' +
      '<option value="reader">Reader</option></select>' +
      '<input name="tier" type="radio" value="free" required />' +
      '<input name="tier" type="radio" value="pro" />' +
      '<input name="attachment" type="file" required />' +
      '<button type="submit">Save preferences</button></form>';
    app.innerHTML +=
      '<form action="/api/v1/search" method="get">' +
      '<input name="q" value="fixture-private-value" />' +
      '<button type="submit" formmethod="post" formaction="/api/v1/users/override">Apply</button></form>';
    app.innerHTML += '<button id="route-action" aria-expanded="false">Route Action</button>';
    document.getElementById("route-action").addEventListener("click", () => {
      fetch("/api/route/users");
    });
  } else if (route.startsWith("#/post/")) {
    const slug = route.split("/").pop();
    fetch("/api/v1/posts/" + slug);
  }
}

function route() {
  render(location.hash || "#/dashboard");
}

window.addEventListener("hashchange", route);
window.addEventListener("DOMContentLoaded", () => {
  route();
  new Worker("/static/worker.js");
  navigator.sendBeacon("/api/beacon", "test");

  let lazyLoaded = false;
  window.addEventListener("scroll", () => {
    const atBottom = window.scrollY + window.innerHeight >= document.body.scrollHeight - 10;
    if (atBottom && !lazyLoaded) {
      lazyLoaded = true;
      fetch("/api/scroll/lazy");
    }
  });

  document.getElementById("load-more").addEventListener("click", () => {
    fetch("/api/items?page=2");       // revealed only on click
  });

  document.getElementById("open-panel").addEventListener("click", () => {
    // pushState route (not a hash) — exercises history hook
    history.pushState({}, "", "/panel/details");
    fetch("/api/v1/panel/details");
    const chunk = document.createElement("script");
    chunk.src = "/static/lazy.js";
    document.head.appendChild(chunk);
  });

  document.getElementById("open-modal").addEventListener("click", () => {
    if (document.getElementById("modal-next")) return;
    const next = document.createElement("button");
    next.id = "modal-next";
    next.textContent = "Continue";
    next.setAttribute("aria-expanded", "false");
    next.addEventListener("click", () => fetch("/api/modal/deep"));
    document.body.appendChild(next);
  });

  document.getElementById("open-popup").addEventListener("click", () => {
    window.open("/popup-page", "fixture-popup");
  });

  document.getElementById("open-generic-dialog").addEventListener("click", () => {
    if (document.getElementById("generic-dialog")) return;
    const backdrop = document.createElement("div");
    backdrop.id = "generic-backdrop";
    backdrop.className = "fixture-backdrop";
    const dialog = document.createElement("section");
    dialog.id = "generic-dialog";
    dialog.className = "fixture-modal";
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-label", "Fixture offer");
    dialog.innerHTML =
      '<button id="generic-dialog-close" class="fixture-modal-close" aria-label="Close">×</button>' +
      '<h2>Optional account offer</h2>' +
      '<button id="generic-dialog-cta">Get Access</button>';
    document.body.append(backdrop, dialog);
    document.getElementById("generic-dialog-close").addEventListener("click", () => {
      dialog.remove();
      backdrop.remove();
      fetch("/api/modal/closed");
    });
    document.getElementById("generic-dialog-cta").addEventListener("click", () => {
      fetch("/api/modal/commercial-action");
    });
  });

  document.getElementById("background-after-dialog").addEventListener("click", () => {
    const endpoint = document.getElementById("generic-dialog")
      ? "/api/modal/background-blocked"
      : "/api/modal/background-after-close";
    fetch(endpoint);
  });

  document.getElementById("hidden-control").addEventListener("click", () => {
    fetch("/api/hidden/should-not-run");
  });

  window.addEventListener("scroll", () => {
    if (document.getElementById("generic-dialog")) {
      fetch("/api/modal/scrolled-while-open");
    }
  });

  document.getElementById("logout-btn").addEventListener("click", () => {
    // If the crawler clicks this, it would "log out" — the logout guard must
    // prevent it. We mark the page so the test can assert it was NOT clicked.
    window.__LOGGED_OUT = true;
    fetch("/api/v1/logout");
  });
});
