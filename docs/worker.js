// The Python package runs inside a worker. Only public code and weights are fetched.
const base = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const progress = stage => self.postMessage({type: "progress", stage});

async function boot() {
  progress("Loading the model…");
  const source = fetch(new URL("assets/engine.zip?v=paper1", self.location.href)).then(res => {
    if (!res.ok) throw new Error("The model could not load.");
    return res.arrayBuffer();
  });
  const {loadPyodide} = await import(base + "pyodide.mjs");
  const runtime = await loadPyodide({indexURL:base});
  progress("Preparing the geometry tools…");
  await runtime.loadPackage(["numpy", "opencv-python", "scipy", "shapely"]);
  runtime.unpackArchive(await source, "zip");
  runtime.runPython(`
import cv2, json
from seams.design import generate, domain, finish
from seams.shapes import read_shapes
from seams.predict import Field
from seams.paper import PaperModel
cv2.setNumThreads(1)
_model = Field()
_study = PaperModel("weights/study")
_cache, _key = None, None
def render(data):
    global _cache, _key
    req = json.loads(data)
    study = req["pattern"] == "paper"
    fresh = (req["id"], req["count"], req["seed"], study)
    if fresh != _key:
        shapes = read_shapes(req["files"])
        if study:
            _cache = _study(shapes, domain(304.8), count=req["count"], seed=req["seed"], upright=True)
        else:
            _cache = generate(shapes, domain(304.8), count=req["count"], seed=req["seed"], upright=True, model=_model, steps=145, highlights=None)
        _key = fresh
    obj = _cache if req["pattern"] in ("grown", "paper") else finish(_cache.board, _cache.anchors, req["seed"], req["pattern"])
    return json.dumps(obj.display(), separators=(",", ":"), allow_nan=False)
`);
  self.postMessage({type:"ready"});
  return runtime;
}

let engine;
let current;
self.onmessage = async ({data}) => {
  current = data.request;
  let py;
  const files = [];
  try {
    engine ??= boot();
    py = await engine;
    if (current !== data.request || data.type === "load") return;
    if (data.images?.length) {
      data.images.forEach((bytes, index) => {
        const name = "drawing-" + index + ".png";
        py.FS.writeFile(name, new Uint8Array(bytes));
        files.push(name);
      });
    } else {
      if (!["figure", "boat", "animal"].includes(data.preset)) throw new Error("Choose a drawing.");
      files.push(data.preset + ".png");
    }
    const {id, count, seed, pattern} = data;
    progress("Growing " + count + " pieces…");
    py.globals.set("_request", JSON.stringify({id, count, seed, pattern, files}));
    const output = JSON.parse(py.runPython("render(_request)"));
    self.postMessage({type:"design", request:data.request, output});
  } catch (e) {
    const message = String(e.message || e).trim().split("\n").at(-1).replace(/^ValueError: /, "");
    self.postMessage({type:"error", request:data.request, message});
  } finally {
    if (data.images?.length) files.forEach(f => py.FS.unlink(f));
  }
};
