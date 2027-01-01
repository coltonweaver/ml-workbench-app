// Shows the course in `root`, then brings in Python, the saved record and the tutor.
import { h, render } from "../vendor/ui.js";
import { connect as connectStorage } from "./state/storage.js";
import { connect as connectTutor } from "./state/tutor.js";
import { python, setUp } from "./state/workbench.js";
import { App } from "./views/shell.js";

export function open(root, course) {
  setUp(course);
  root.replaceChildren();
  render(h(App), root);
  python.start();
  connectStorage();
  connectTutor();
}
