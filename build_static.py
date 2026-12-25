"""Build a self-contained PyScript/MicroPython site, without training code."""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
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


# Assemble mixed-precision SIMD kernels without a WebAssembly toolchain.
SIMD_BATCH = ((96, 96), (96, 288), (288, 96))
SIMD_SINGLE = ((50, 96), (29, 96), (11, 96), (96, 96), (96, 48), (96, 32), (134, 32), (102, 32))
F32, F64 = 4, 8
HEAD_WIDTH = 24
QKV_STRIDE = 3 * 96 * F64


def _leb(value, signed=False):
    """Wasm indices use unsigned LEB128, i32.const uses signed LEB128."""
    if value < (64 if signed else 128):
        return bytes([value])
    return bytes([128 | (value & 127)]) + _leb(value >> 7, signed)


def _sized(data):
    return _leb(len(data)) + data


def _section(tag, data):
    return bytes([tag]) + _sized(data)


def _get(index):
    return b"\x20" + _leb(index)


def _set(index):
    return b"\x21" + _leb(index)


def _const(value):
    return b"\x41" + _leb(value, signed=True)


def _advance(index, count):
    return _get(index) + _const(count) + ADD + _set(index)


def _load(index, pair):
    return _get(index) + b"\xfd\x00\x04" + _leb(16 * pair)  # v128.load


ADD, MUL = b"\x6a", b"\x6c"
LOOP = b"\x03\x40"
REPEAT_IF_LESS = b"\x49\x0d\x00\x0b"  # i32.lt_u, br_if 0, end
F64X2_MUL, F64X2_ADD = b"\xfd\xf2\x01", b"\xfd\xf0\x01"
F32X4_MUL, F32X4_ADD = b"\xfd\xe6\x01", b"\xfd\xe4\x01"


def _projection(inputs, outputs, *, batch):
    # Batch tiles are 3 x 12 (f32x4), single-vector tiles are 1 x 8 (f64x2).
    if batch:
        rows, vectors, size = 3, 3, F32
        splat, mul, add = b"\xfd\x09\x02", F32X4_MUL, F32X4_ADD
    else:
        rows, vectors, size = 1, 4, F64
        splat, mul, add = b"\xfd\x0a\x03", F64X2_MUL, F64X2_ADD
    # Three i32 arguments followed by six i32 locals. All offsets are bytes.
    weights, count, output, column, src, dst, cursor, tile_end, src_end = range(9)
    first_acc = 9
    tile_bytes = vectors * 16
    scalar = first_acc + rows * vectors
    vector = scalar + 1
    code = bytearray(b"\x02\x06\x7f" + _leb(rows * vectors + 1 + vectors) + b"\x7b")

    def acc(row, lane):
        return first_acc + row * vectors + lane

    # Each packed tile starts with its biases.
    code += _get(count) + _const(inputs * size) + MUL + _set(src_end)
    code += LOOP
    code += _get(weights) + _const((inputs + 1) * tile_bytes) + ADD + _set(tile_end)
    code += _const(0) + _set(src) + _get(output) + _get(column) + ADD + _set(dst)

    # The caller reserves space for a partial last tile.
    code += LOOP
    for lane in range(vectors):
        initial = b"\xfd\x0c" + bytes(16) if batch else _load(weights, lane)
        for row in range(rows):
            code += initial + _set(acc(row, lane))
    code += _get(weights) + _const(tile_bytes) + ADD + _set(cursor)

    # Preserve input order and separate multiply/add (no relaxed SIMD FMA).
    code += LOOP
    for lane in range(vectors):
        code += _load(cursor, lane) + _set(vector + lane)
    for row in range(rows):
        code += _get(src) + splat + _leb(row * inputs * size) + _set(scalar)
        for lane in range(vectors):
            index = acc(row, lane)
            code += _get(index) + _get(vector + lane) + _get(scalar) + mul + add + _set(index)
    code += _advance(src, size) + _advance(cursor, tile_bytes) + _get(cursor) + _get(tile_end) + REPEAT_IF_LESS

    for row in range(rows):
        for lane in range(vectors):
            offset = row * outputs * size + lane * 16
            code += _get(dst) + _get(acc(row, lane))
            if batch:
                code += _load(weights, lane) + add  # NumPy applies bias after the FP32 dot product.
            code += b"\xfd\x0b\x04" + _leb(offset)  # v128.store
    code += _advance(dst, rows * outputs * size) + _advance(src, (rows - 1) * inputs * size)
    code += _get(src) + _get(src_end) + REPEAT_IF_LESS
    code += _get(tile_end) + _set(weights) + _advance(column, tile_bytes)
    code += _get(column) + _const(outputs * size) + REPEAT_IF_LESS
    return _sized(code + b"\x0b")


def _attention_scores():
    """Dot one query with two keys at a time, writing scores at byte zero."""
    key, end, query, dst, second, acc = range(6)
    code = bytearray(b"\x02\x02\x7f\x01\x7b")  # two i32 locals and one v128
    code += LOOP
    # Duplicate an odd final key rather than reading a key from the next board.
    code += _get(key) + _const(QKV_STRIDE) + ADD + _set(second)
    code += _get(second) + _get(key) + _get(second) + _get(end) + b"\x49\x1b" + _set(second)  # lt_u, select
    code += b"\xfd\x0c" + bytes(16) + _set(acc)  # v128.const zero
    for offset in range(0, HEAD_WIDTH * F64, F64):
        code += _get(acc) + _get(query) + b"\xfd\x0a\x03" + _leb(offset)
        code += _get(second) + _get(key) + b"\xfd\x0a\x03" + _leb(offset)
        code += b"\xfd\x57\x03" + _leb(offset) + b"\x01"  # v128.load64_lane 1
        code += F64X2_MUL + F64X2_ADD + _set(acc)
    code += _get(dst) + _get(acc) + b"\xfd\x0b\x04\x00"
    code += _advance(dst, 16) + _advance(key, 2 * QKV_STRIDE) + _get(key) + _get(end) + REPEAT_IF_LESS
    return _sized(code + b"\x0b")


def _attention_values():
    """Sum values in board order using the probabilities at byte zero."""
    value, end, dst, probability, scalar = range(5)
    pairs = HEAD_WIDTH // 2
    code = bytearray(b"\x02\x01\x7f" + _leb(1 + pairs) + b"\x7b")
    code += LOOP + _get(probability) + b"\xfd\x0a\x03\x00" + _set(scalar)
    for pair in range(pairs):
        acc = 5 + pair  # Wasm locals start at zero.
        code += _get(acc) + _get(scalar) + _load(value, pair) + F64X2_MUL + F64X2_ADD + _set(acc)
    code += _advance(probability, F64) + _advance(value, QKV_STRIDE) + _get(value) + _get(end) + REPEAT_IF_LESS
    for pair in range(pairs):
        code += _get(dst) + _get(5 + pair) + b"\xfd\x0b\x04" + _leb(16 * pair)
    return _sized(code + b"\x0b")


def _layer_norm():
    """Normalize 96-wide rows in place before the QKV and FFN projections."""
    row, count, weights, end, cursor, limit, w, mean, variance, delta, scale, means, scales = range(13)
    code = bytearray(b"\x03\x04\x7f\x04\x7c\x02\x7b")  # four i32, four f64, two v128
    width = 96
    size = width * F64
    add, sub, mul, div, sqrt = b"\xa0", b"\xa1", b"\xa2", b"\xa3", b"\x9f"
    load, splat, sub_pair = b"\x2b\x03\x00", b"\xfd\x14", b"\xfd\xf1\x01"

    def number(value):
        return b"\x44" + struct.pack("<d", value)

    code += _get(row) + _get(count) + _const(size) + MUL + ADD + _set(end) + LOOP
    code += _get(row) + _const(size) + ADD + _set(limit)
    # Match layerNorm's scalar reductions, including division before addition.
    code += _get(row) + _set(cursor) + number(0) + _set(mean) + LOOP
    code += _get(mean) + _get(cursor) + load + number(width) + div + add + _set(mean)
    code += _advance(cursor, F64) + _get(cursor) + _get(limit) + REPEAT_IF_LESS
    code += _get(row) + _set(cursor) + number(0) + _set(variance) + LOOP
    code += _get(cursor) + load + _get(mean) + sub + _set(delta)
    code += _get(variance) + _get(delta) + _get(delta) + mul + add + _set(variance)
    code += _advance(cursor, F64) + _get(cursor) + _get(limit) + REPEAT_IF_LESS
    code += number(1) + _get(variance) + number(width) + div + number(1e-5) + add + sqrt + div + _set(scale)
    # Only the independent affine outputs are vectorized.
    code += _get(mean) + splat + _set(means) + _get(scale) + splat + _set(scales)
    code += _get(row) + _set(cursor) + _get(weights) + _set(w) + LOOP
    code += _get(cursor) + _load(cursor, 0) + _get(means) + sub_pair + _get(scales) + F64X2_MUL
    code += _load(w, 0) + F64X2_MUL + _load(w, width // 2) + F64X2_ADD + b"\xfd\x0b\x04\x00"
    code += _advance(w, 16) + _advance(cursor, 16) + _get(cursor) + _get(limit) + REPEAT_IF_LESS
    code += _get(limit) + _set(row) + _get(row) + _get(end) + REPEAT_IF_LESS
    return _sized(code + b"\x0b")


def _gelu():
    """Apply GELU in place to pairs of FP64 values in the expanded FFN rows."""
    ptr, count, _, end, x, y, exp = range(7)
    code = bytearray(b"\x02\x01\x7f\x03\x7b")  # one i32 local and three v128
    div, minimum, maximum = b"\xfd\xf3\x01", b"\xfd\xf4\x01", b"\xfd\xf5\x01"

    def pair(value):
        return b"\xfd\x0c" + struct.pack("<dd", value, value)

    # GELU(x) = x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715*x^3))).
    # Each nonempty row is 288 doubles, so no partial vector is needed.
    code += _get(ptr) + _get(count) + _const(F64) + MUL + ADD + _set(end) + LOOP
    code += _load(ptr, 0) + _set(x)
    code += _get(x) + pair(0.044715) + _get(x) + F64X2_MUL
    code += _get(x) + F64X2_MUL + _get(x) + F64X2_MUL + F64X2_ADD
    code += pair(-2 * 0.7978845608028654) + F64X2_MUL
    # Saturate the tails and approximate exp(y/64) on [-0.625, 0.625]
    # with a degree-ten Taylor polynomial, then square six times.
    code += pair(40) + minimum + pair(-40) + maximum
    code += pair(1 / 64) + F64X2_MUL + _set(y)
    code += pair(1 / math.factorial(10))
    for power in range(9, -1, -1):
        code += _get(y) + F64X2_MUL + pair(1 / math.factorial(power)) + F64X2_ADD
    code += _set(exp)
    for _ in range(6):
        code += _get(exp) + _get(exp) + F64X2_MUL + _set(exp)
    code += _get(ptr) + _get(x) + pair(1) + _get(exp) + F64X2_ADD + div
    code += b"\xfd\x0b\x04\x00" + _advance(ptr, 16)
    code += _get(ptr) + _get(end) + REPEAT_IF_LESS
    return _sized(code + b"\x0b")


def build_simd():
    """All kernels take three i32 parameters and write to shared scratch memory."""
    functions = {f"f32_{i}_{o}": _projection(i, o, batch=True) for i, o in SIMD_BATCH}
    functions.update({f"s{i}_{o}": _projection(i, o, batch=False) for i, o in SIMD_SINGLE})
    functions.update(scores=_attention_scores(), values=_attention_values(), norm96=_layer_norm(), gelu=_gelu())
    count = len(functions)
    exports = _sized(b"memory") + b"\x02\x00"
    for index, name in enumerate(functions):
        exports += _sized(name.encode()) + b"\x00" + _leb(index)
    return (
        b"\0asm\x01\0\0\0"
        + _section(1, b"\x01\x60\x03\x7f\x7f\x7f\x00")
        + _section(3, _leb(count) + bytes(count))
        + _section(5, b"\x01\x00" + _leb(80))  # 5 MiB for inputs, outputs and packed weights
        + _section(7, _leb(count + 1) + exports)
        + _section(10, _leb(count) + b"".join(functions.values()))
    )


def render(output, model_path):
    if not output.is_dir():
        output.mkdir(parents=True)
    (output / "model.bin.gz").write_bytes(deployment_bytes(model_path))
    (output / "simd.wasm").write_bytes(build_simd())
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
        "ai/effects",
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
        "compat/_sha512",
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
    for name in (
        "bridge.mjs",
        "worker.py",
        "checkmate-workers.mjs",
        "micropython-loader.mjs",
        "inference.mjs",
        "features.mjs",
    ):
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
