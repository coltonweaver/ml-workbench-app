# ML Workbench as a Claude artifact

The same course as the Mac app, in one page laid out for a foldable phone. It
reads the lessons, hidden tests and solutions in `content/` and the package
in `python/workbench`, so a change there reaches both. The Mac app doesn't
depend on anything in here.

Python runs in the page (Pyodide in a worker), so there is no server and
nothing to install. PyTorch has no build for browsers: `py/torch` is a small
stand-in on NumPy with the calls that the lessons use.

## Build

```sh
python3 web/build.py            # writes web/dist; the first time it downloads Pyodide's release
python3 web/build.py --quick    # only the app and the course, once the runtime is there
node web/tests/host.mjs 8000    # serves web/dist the way the artifact host does
```

| | |
|---|---|
| `app/` | the page: `js/state` keeps the record, files and layout, `js/python` talks to the worker, `js/views` and `js/instruments` draw |
| `content/web.yaml` | what a lesson needs to work on a page: wording, smaller training runs, the setup its examples expect |
| `py/` | the Python that only the page uses: `workbench_runner` (runs, checks, completions), `torch`, and parts of `workbench` |
| `native/` | NumPy's hot loops in WebAssembly SIMD, since Pyodide's NumPy has no BLAS; the compiled file is committed |
| `models/train_gpt.py` | trains the small GPT that ships with modules 5 to 7 |
| `runtime.py`, `course.py` | pack Pyodide and the lessons into files that the host will serve |
| `vendor/` | rebuilds the libraries in `app/vendor` |

## Poses

`app/js/state/layout.js` picks one of four from the shape of the window, or
from the viewport segments where a browser reports them:

- **fold**, the outer screen: one page at a time and a dock.
- **rail**, the outer screen on its side: the dock becomes a rail, and code
  runs beside its output.
- **book**, open with the hinge upright: reading on the left, code on the right.
- **stand**, open with the hinge across: reading above, code and controls below.

Opening or closing the phone keeps everything where it was. The line between
two halves starts on the hinge and can be dragged. A Mac gets `book`.

## Tests

Each needs a build. `page.mjs` also needs Playwright with its Chromium.

```sh
node web/tests/page.mjs         # uses the page by touch, in every pose
node web/tests/lessons.mjs      # every solution passes, every stub fails, every planted bug is caught
node web/tests/examples.mjs     # every example runs on its own
node web/tests/storage.mjs      # two devices' work is merged, never overwritten
node web/tests/devices.mjs      # files through random histories, on three devices with two windows each: no word lost, no false alarm
PYTHONPATH=python node web/tests/state.mjs                      # progress and review rules agree with the Mac app
python -m pytest web/tests/test_completion.py                   # completions
uv run --project python python web/tests/compare_torch.py       # py/torch agrees with PyTorch
```

`lessons.mjs` and `examples.mjs` take module or lesson numbers. Everything at
once takes a quarter of an hour, so run them side by side.

## Publish

`web/dist` is the artifact: publish the folder with `index.html` at its top.
The host serves text, JSON, JavaScript and WebAssembly, but no archives or
`.py` files, which is why `runtime.py` packs Python as JSON.

Python is 31 MB. The page keeps it on the device, each file under its hash, so
a new version downloads only what changed. It keeps its own things in the same
kind of cache (`js/state/device.js`): an artifact is a page in a frame, and
Safari clears the localStorage and IndexedDB of those when it quits.

The page declares these capabilities and works without any of them:

| | |
|---|---|
| `ui: {claims: "all"}` | hides the host's buttons; the Files sheet has its own |
| `db`, `user` | the record and the learner's files, private to each person, merged between devices |
| `sample` | the tutor, on the reader's own Claude account |
| `downloads` | "Save a copy of everything" |
