"use strict";
const notification = document.querySelector("dialog");
if ("BroadcastChannel" in window) {
  const events = new BroadcastChannel("selfplay-connected");
  events.postMessage("connected");
  events.close();
}
if (new URL(location.href).searchParams.has("first")) {
  history.replaceState(null, "", "/auth/connected");
  notification.showModal();
  notification.onclose = () => window.close();
} else window.close();
