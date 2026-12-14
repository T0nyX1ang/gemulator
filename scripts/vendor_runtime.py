"""Fetch pinned official npm distributions; no npm or pip install is needed."""

import base64
import hashlib
import io
import json
import os
import tarfile
from urllib.request import urlopen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, "static", "web", "vendor")
PACKAGES = (
    ("@pyscript/core", "0.7.31", "pyscript"),
    ("@micropython/micropython-webassembly-pyscript", "1.28.0-6", "micropython"),
)


def main():
    if not os.path.isdir(TARGET):
        os.makedirs(TARGET)
    manifest = {}
    for package, version, folder in PACKAGES:
        with urlopen("https://registry.npmjs.org/" + package + "/" + version, timeout=60) as stream:
            metadata = json.loads(stream.read().decode("utf-8"))
        with urlopen(metadata["dist"]["tarball"], timeout=60) as stream:
            data = stream.read()
        integrity = metadata["dist"].get("integrity", "")
        if integrity.startswith("sha512-"):
            actual = base64.b64encode(hashlib.sha512(data).digest()).decode("ascii")
            if actual != integrity[len("sha512-") :]:
                raise ValueError("Runtime archive integrity mismatch")
        destination = os.path.realpath(os.path.join(TARGET, folder))
        files = {}
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                name = member.name.split("/", 1)[1]
                if folder == "pyscript":
                    if name.startswith("dist/"):
                        name = name[len("dist/") :]
                    elif name != "LICENSE":
                        continue
                    if name.endswith(".map"):
                        continue
                path = os.path.realpath(os.path.join(destination, name))
                if not path.startswith(destination + os.sep):
                    raise ValueError("Runtime archive path escapes destination")
                parent = os.path.dirname(path)
                if not os.path.isdir(parent):
                    os.makedirs(parent)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Runtime archive member is not a file: {member.name}")
                with source:
                    content = source.read()
                with open(path, "wb") as stream:
                    stream.write(content)
                files[name] = hashlib.sha256(content).hexdigest()
        if folder == "micropython":
            # The npm binary archive declares MIT but omits the license text.
            license_url = "https://raw.githubusercontent.com/micropython/micropython/v1.28.0/LICENSE"
            with urlopen(license_url, timeout=60) as stream:
                content = stream.read()
            with open(os.path.join(destination, "LICENSE"), "wb") as stream:
                stream.write(content)
            files["LICENSE"] = hashlib.sha256(content).hexdigest()
        manifest[folder] = {"package": package, "version": version, "integrity": integrity, "sha256": files}
        print(package, version, len(files), flush=True)
    with open(os.path.join(TARGET, "manifest.json"), "w", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
