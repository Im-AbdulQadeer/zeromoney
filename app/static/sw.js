// Zero Money Trading Terminal V2 - Service Worker (Background Web Push)
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("push", (event) => {
  let data = { title: "Zero Money Terminal", body: "New market update", sentiment: "INFO", url: "/notifications" };
  try {
    if (event.data) data = Object.assign(data, event.data.json());
  } catch (_) {}
  const prefix = data.sentiment === "PROFIT" ? "[PROFIT] " : (data.sentiment === "LOSS" ? "[LOSS] " : "");
  const options = {
    body: data.body || "",
    icon: "/static/img/logo-icon.png",
    badge: "/static/img/logo-icon.png",
    tag: data.account_id ? `zm-${data.account_id}-${data.sentiment}` : "zm-alert",
    data: { url: data.url || "/notifications" },
  };
  event.waitUntil(self.registration.showNotification(prefix + (data.title || "Zero Money"), options));
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || "/";
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clients) => {
      for (const client of clients) {
        if ("focus" in client) {
          client.navigate(targetUrl);
          return client.focus();
        }
      }
      return self.clients.openWindow(targetUrl);
    })
  );
});
