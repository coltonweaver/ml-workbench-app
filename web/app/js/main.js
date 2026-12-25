import { h, render } from "../vendor/ui.js";
import { connect as connectStorage } from "./state/storage.js";
import { connect as connectTutor } from "./state/tutor.js";
import { python, setUp } from "./state/workbench.js";
import { App } from "./views/shell.js";

const root = document.getElementById("app");

// iOS zooms in on a field whose text is under 16px, or when it feels like it;
// this page has its own layout for typing. Elsewhere, leave zooming alone.
if (CSS.supports("-webkit-touch-callout", "none")) {
  document.querySelector('meta[name="viewport"]').content += ", maximum-scale=1";
}

async function open() {
  const response = await fetch(new URL("../course/lessons.json", import.meta.url));
  if (!response.ok) throw new Error(`the server answered ${response.status}`);
  setUp(await response.json());
  root.replaceChildren();
  render(h(App), root);
  python.start();
  connectStorage();
  connectTutor();
}

open().catch((error) => {
  console.error(error);
  const message = document.createElement("p");
  message.className = "opening";
  message.textContent = `The course didn't load: ${error.message}. Check your connection and reload.`;
  root.replaceChildren(message);
});
