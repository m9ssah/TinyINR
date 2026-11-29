"""Run with: modal run scripts/modal_overfit.py --input-image /path/to/photo.jpg"""

from io import BytesIO
from pathlib import Path
import subprocess
import tempfile

import modal


ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11"
    )
    .entrypoint([])
    .apt_install("build-essential")
    .pip_install("cmake==3.28.4")
    .add_local_file(ROOT / "CMakeLists.txt", "/root/TinyINR/CMakeLists.txt")
)
for folder in ("include", "src", "examples", "tests", "benchmarks"):
    image = image.add_local_dir(ROOT / folder, f"/root/TinyINR/{folder}")

app = modal.App("tinyinr-overfit")


@app.function(image=image, gpu="T4", timeout=1800)
def train(ppm: bytes, steps: int):
    if steps <= 0:
        raise ValueError("steps must be positive")
    Path("/tmp/input.ppm").write_bytes(ppm)
    subprocess.run(
        ["cmake", "-S", "/root/TinyINR", "-B", "/tmp/build",
         "-DCMAKE_BUILD_TYPE=Release"], check=True
    )
    subprocess.run(
        ["cmake", "--build", "/tmp/build", "--target", "overfit_image", "-j", "4"],
        check=True,
    )
    with tempfile.TemporaryDirectory() as output:
        subprocess.run(
            ["/tmp/build/overfit_image", "/tmp/input.ppm", str(steps),
             "0.001", "50", "250", f"{output}/overfit", "8", "42"], check=True
        )
        return {p.name: p.read_bytes() for p in Path(output).iterdir()}


@app.local_entrypoint()
def main(input_image: str, steps: int = 2000):
    from PIL import Image, ImageOps

    if steps <= 0:
        raise ValueError("steps must be positive")
    # A small full-image batch keeps this initial GPU test inexpensive.
    with Image.open(input_image) as source:
        prepared = ImageOps.fit(
            ImageOps.exif_transpose(source).convert("RGB"), (64, 64),
            method=Image.Resampling.LANCZOS,
        )
    buffer = BytesIO()
    prepared.save(buffer, format="PPM")
    output_root = ROOT / "output"
    output_root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="modal-overfit-", dir=output_root))
    prepared.save(output / "input.png")
    for name, data in train.remote(buffer.getvalue(), steps).items():
        path = output / name
        path.write_bytes(data)
        if path.suffix == ".ppm":
            with Image.open(path) as reconstruction:
                reconstruction.save(path.with_suffix(".png"))
    print(f"Results downloaded to {output}")
