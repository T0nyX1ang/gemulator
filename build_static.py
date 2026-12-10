"""Build a self-contained PyScript/MicroPython site, without training code."""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from gemulator.ai.mcts.checkpoint import DEFAULT_MODEL, deployment_bytes
from gemulator.ai.mcts.model import ModelWeights

ROOT = Path(__file__).resolve().parent
BOOTSTRAP = """<script>
globalThis.Gemulator = {};
Gemulator.ready = new Promise((resolve, reject) => {
  Gemulator.resolveReady = resolve;
  Gemulator.rejectReady = reject;
});
Gemulator.request = (...args) => Gemulator.ready.then(api => api.request(...args));
Gemulator.getState = () => Gemulator.request('/api/state');
</script>
<script type="module" src="./bridge.mjs"></script>
"""


def read(path):
    with path.open("r", encoding="utf-8") as stream:
        return stream.read()


def write(path, text):
    if not path.parent.is_dir():
        path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(text)


def checked_output(output):
    """A rebuild may replace its own files, never unrelated source/user files."""
    # Canonicalize the path before checking source/output overlap.
    output = Path(os.path.realpath(str(output.absolute())))
    protected = (
        ROOT / name for name in ("gemulator", "config", "static", "scripts", "tests", ".git", ".venv", ".uv-cache", ".vscode")
    )
    if output == ROOT or output in ROOT.parents:
        raise ValueError("Build output cannot replace the project root or its parents")
    for source in protected:
        source = Path(os.path.realpath(str(source)))
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Build output overlaps source or environment files: " + str(source))
    if output.exists() and not output.is_dir():
        raise ValueError("Build output must be a directory")
    if not output.is_dir() or not list(output.iterdir()):
        return output
    manifest_path = output / "build-manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Output is not an empty or previously generated site: " + str(output))
    manifest = json.loads(read(manifest_path))
    if manifest.get("engine") != "micropython" or not isinstance(manifest.get("files"), dict):
        raise ValueError("Unknown build manifest")
    expected = set(manifest["files"])
    expected.add("build-manifest.json")
    for relative in expected:
        target = output / relative
        if target.resolve() == output or output not in target.resolve().parents or "\\" in relative:
            raise ValueError("Invalid build manifest path: " + relative)
    directories = set()
    for relative in expected:
        directories.update((output / relative).parents)
    for target in output.rglob("*"):
        if target.is_symlink():
            raise ValueError("Symbolic links are not allowed in generated output")
        relative = str(target.relative_to(output)).replace(os.sep, "/")
        if target.is_file():
            if relative not in expected:
                raise ValueError("Output contains an unrelated file: " + relative)
            if relative != "build-manifest.json":
                with target.open("rb") as stream:
                    digest = hashlib.sha256(stream.read()).hexdigest()
                if digest != manifest["files"][relative]:
                    raise ValueError("Generated file was edited; use a new output directory: " + relative)
        elif target not in directories:
            raise ValueError("Output contains an unrelated directory: " + relative)
    return output


def render(output, model_path):
    if not output.is_dir():
        output.mkdir(parents=True)
    (output / "model.bin.gz").write_bytes(deployment_bytes(model_path))
    files = {}
    # Only the browser runtime is needed; model packing happens on the host.
    names = (
        "__init__",
        "api",
        "catalog",
        "engine",
        "rules",
        "storage",
        "ai/__init__",
        "ai/runtime",
        "ai/backend/__init__",
        "ai/backend/browser",
        "ai/checkmate/__init__",
        "ai/checkmate/analysis",
        "ai/checkmate/solver",
        "ai/mcts/__init__",
        "ai/mcts/action_ids",
        "ai/mcts/board",
        "ai/mcts/features",
        "ai/mcts/search",
        "compat/__init__",
        "compat/_runtime",
        "compat/bounded_cache",
        "compat/micro_stdlib",
        "compat/records",
    )
    for name in names:
        relative = name + ".py"
        source = ROOT / "gemulator" / relative
        destination = output / "python/gemulator" / relative
        if not destination.parent.is_dir():
            destination.parent.mkdir(parents=True)
        shutil.copyfile(str(source), str(destination))
        files["./python/gemulator/" + relative] = "./gemulator/" + relative
    write(output / "pyscript.json", json.dumps({"files": files, "sync_main_only": True}, indent=2))
    for name in ("app.js", "styles.css", "theme.js"):
        source = ROOT / "static" / name
        destination = output / "static" / name
        if not destination.parent.is_dir():
            destination.parent.mkdir(parents=True)
        shutil.copyfile(str(source), str(destination))
    html = read(ROOT / "static/index.html")
    html = html.replace('"/static/', '"./static/')
    html = html.replace('<script src="./static/app.js"', BOOTSTRAP + '<script src="./static/app.js"')
    html = html.replace("</head>", '<link rel="icon" href="data:,">\n</head>')
    html = html.replace("刷新网页保留进度，重启服务后重新开局", "刷新网页保留进度，关闭标签页后通常清空")
    html = html.replace("进度暂存于内存 · 重启后重置", "进度暂存于此标签页 · 刷新可继续")
    html = html.replace("局面数据也可以通过 /api/state 获取。", "游戏规则与 AI 在浏览器中运行。")
    write(output / "index.html", html)
    for name in ("bridge.mjs", "worker.py", "checkmate-workers.mjs", "micropython-loader.mjs", "inference.mjs"):
        shutil.copyfile(str(ROOT / "static/web" / name), str(output / name))
    vendor = ROOT / "static/web/vendor"
    if not (vendor / "manifest.json").is_file():
        raise ValueError("Run scripts/vendor_runtime.py first")
    vendor_manifest = json.loads(read(vendor / "manifest.json"))
    for folder, definition in vendor_manifest.items():
        for relative, expected in definition["sha256"].items():
            # Optional terminal/editor libraries are kept for PyScript's lazy
            # module imports. Their Python interpreter is never Pyodide.
            source = vendor / folder / relative
            with source.open("rb") as stream:
                data = stream.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Runtime resource changed: " + relative)
            target = output / "vendor" / folder / relative
            if not target.parent.is_dir():
                target.parent.mkdir(parents=True)
            with target.open("wb") as stream:
                stream.write(data)
    shutil.copyfile(str(vendor / "manifest.json"), str(output / "vendor/manifest.json"))
    write(output / "_headers", "/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n")
    manifest = {
        "engine": "micropython",
        "runtime": {folder: item["version"] for folder, item in vendor_manifest.items()},
        "model_source": model_path.name,
        "model_schema": ModelWeights.schema,
        "search": "mcts",
        "training_included": False,
        "files": {},
    }
    for source in sorted(output.rglob("*")):
        if source.is_file() and source.name != "build-manifest.json":
            relative = str(source.relative_to(output)).replace(os.sep, "/")
            with source.open("rb") as stream:
                manifest["files"][relative] = hashlib.sha256(stream.read()).hexdigest()
    write(output / "build-manifest.json", json.dumps(manifest, indent=2))


def build(output, model_path=DEFAULT_MODEL):
    output = checked_output(output)
    if not output.parent.is_dir():
        output.parent.mkdir(parents=True)
    # Validate and render everything before replacing a previously built site.
    # TemporaryDirectory creates a known directory inside the checked parent.
    with TemporaryDirectory(prefix="." + output.name + "-build-", dir=str(output.parent)) as temporary:
        staging = Path(temporary) / "site"
        render(staging, model_path)
        checked_output(output)
        if output.is_dir():
            for target in sorted(output.rglob("*"), key=lambda path: len(path.parts), reverse=True):
                if target.is_file():
                    target.unlink()
                else:
                    target.rmdir()
        else:
            output.mkdir()
        # Windows preview servers may keep output as their current directory.
        # Preserve that directory while replacing only verified build files.
        for source in staging.iterdir():
            source.rename(output / source.name)
    archive = output.with_name(output.name + ".zip")
    with zipfile.ZipFile(str(archive), "w", zipfile.ZIP_DEFLATED) as bundle:
        for source in sorted(output.rglob("*")):
            if source.is_file():
                bundle.write(str(source), str(source.relative_to(output)).replace(os.sep, "/"))
    return output, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/static")
    parser.add_argument("--ai-model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    output, archive = build(args.output, args.ai_model)
    print("Static site:", output)
    print("Archive:", archive)


if __name__ == "__main__":
    main()
