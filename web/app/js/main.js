import { load } from "./state/device.js";

const root = document.getElementById("app");

// iOS zooms in on a field whose text is under 16px, or when it feels like it;
// this page has its own layout for typing. Elsewhere, leave zooming alone.
if (CSS.supports("-webkit-touch-callout", "none")) {
  document.querySelector('meta[name="viewport"]').content += ", maximum-scale=1";
}

async function course() {
  const response = await fetch(new URL("../course/lessons.json", import.meta.url));
  if (!response.ok) throw new Error(`the server answered ${response.status}`);
  return response.json();
}

// The app's parts read what this device remembers as they load, so that comes first.
Promise.all([load().then(() => import("./app.js")), course()])
  .then(([app, course]) => app.open(root, course))
  .catch((error) => {
    console.error(error);
    const message = document.createElement("p");
    message.className = "opening";
    message.textContent = `The course didn't load: ${error.message}. Check your connection and reload.`;
    root.replaceChildren(message);
  });
