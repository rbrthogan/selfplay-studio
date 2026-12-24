// A failed module download must leave a way back into the same local run.
import("./studio.js").catch((error) => {
  console.error("Could not start Studio", error);
  const loading = document.getElementById("loading");
  if (loading.hidden) return;
  const message = document.createElement("p");
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "link";
  retry.textContent = "Reload Studio";
  retry.onclick = () => location.reload();
  message.append("Studio couldn’t load its interface. ", retry);
  loading.replaceChildren(message);
});
