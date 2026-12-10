# DeepLSD Inference Distribution

This folder bundles the inference demo, the complete DeepLSD Python package,
the Wireframe checkpoint, and a sample input image. The Python package does
not need to be copied or installed from the parent repository.

## Setup

Use Python with a PyTorch build suitable for your CPU or CUDA environment.
Install PyTorch first if it is not already available, then install the demo
dependencies:

```bash
python -m pip install -r requirements.txt
```

`pytlsd` is a C++ extension and must be built for the target system. Install a
C++17 compiler and CMake, then install its Python build requirements and build
the extension from the bundled sources:

```bash
python -m pip install -r third_party/pytlsd/requirements.txt
python -m pip install ./third_party/pytlsd
```

The build requirements install a Python-version-compatible pybind11 release;
the build does not depend on fetching a git submodule. No platform-specific
compiled extension is included.

## Run / smoke tests

From this directory, run the DeepLSD detector:

```bash
python demo_inference.py
```

For traditional LSD detection using `pytlsd`, run:

```bash
python demo_pytlsd.py
```

By default, the demo reads images recursively from `test_images/`, loads
`weights/deeplsd_wireframe.tar` for DeepLSD inference, and writes the
original-resolution line overlays to `test_images_output/`. The `demo_pytlsd.py`
script uses only the traditional LSD detector. Add images under `test_images/`
to process them.

## Included content

- `demo_inference.py`: inference and visualization demo.
- `demo_pytlsd.py`: traditional LSD inference demo using `pytlsd`.
- `deeplsd/`: complete DeepLSD Python source package and configuration files.
- `weights/deeplsd_wireframe.tar`: pretrained model checkpoint.
- `test_images/`: sample input image.
- `third_party/pytlsd/`: native extension sources and build configuration.

The `requirements.txt` file lists Python runtime dependencies. The
`pytlsd` build also needs a working C++17 toolchain and CMake; install any
system development packages required by your platform.
