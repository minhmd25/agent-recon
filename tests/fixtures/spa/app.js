// Minimal hash-routing SPA that makes XHR/fetch calls per route, so the recon
// crawler has dynamic endpoints to discover (not visible in the static HTML).

function render(route) {
  const app = document.getElementById("app");
  app.innerHTML = "<h1>" + route + "</h1>";

  if (route.startsWith("#/dashboard")) {
    fetch("/api/v1/dashboard/stats");
    const xhr = new XMLHttpRequest();
    xhr.open("GET", "/api/v1/notifications");
    xhr.send();
    app.innerHTML += '<form id="search" action="/api/v1/search" method="get">' +
      '<input name="q" type="search" placeholder="search" />' +
      '<button type="submit">Search</button></form>';
  } else if (route.startsWith("#/users")) {
    fetch("/api/v1/users?page=1");
    fetch("/api/v1/users/42");        // id -> should template to {id}
    fetch("/api/v1/users/99");
    app.innerHTML +=
      '<form id="invite" action="/api/v1/users/invite" method="post">' +
      '<input name="email" type="email" required />' +
      '<input name="role" />' +
      '<button type="submit">Invite</button></form>';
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

  document.getElementById("load-more").addEventListener("click", () => {
    fetch("/api/items?page=2");       // revealed only on click
  });

  document.getElementById("open-panel").addEventListener("click", () => {
    // pushState route (not a hash) — exercises history hook
    history.pushState({}, "", "/panel/details");
    fetch("/api/v1/panel/details");
  });

  document.getElementById("logout-btn").addEventListener("click", () => {
    // If the crawler clicks this, it would "log out" — the logout guard must
    // prevent it. We mark the page so the test can assert it was NOT clicked.
    window.__LOGGED_OUT = true;
    fetch("/api/v1/logout");
  });
});
