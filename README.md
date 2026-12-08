<p align="center">
  <img src="assets/logo.png" alt="HueTrace logo" width="200">
</p>

# HueTrace

Turns a folder of photos into printable coloring pages: black line art on a
transparent or white page, sized for printing, with an optional PDF of the whole
batch. Everything runs on your own machine. No accounts, no uploads, no API keys.

I built it for a homemade coloring book of family and dog photos. The pages are a
starting point. I touched mine up by hand in Procreate before printing.

## How it works

Each photo is trimmed to where the subject actually is, traced into line art, fitted
to the page, and saved as a PNG. Phone rotation is respected, letterbox bars from
screenshots and scans are cut off, and wide shots sit near the top of the page so
there's room underneath.

There are two ways to trace:

**Classic** is plain image processing with OpenCV, no machine learning. It smooths
out texture while keeping shapes, finds edges using color as well as brightness,
throws away tiny specks, and draws what's left with thicker lines where the edges
are stronger. It's fast but traces everything, so busy backgrounds like leaves,
gravel or carpet get busy too. Cutting the background out first (iPhone Photos can
do this, so can most editors) and saving as a transparent PNG fixes that. Only the
subject gets traced and its outline becomes one clean line.

**Enhanced** uses two small models that run locally: a line-drawing network
([Informative Drawings](https://github.com/carolineec/informative-drawings), MIT)
for more hand-drawn looking lines, and [rembg](https://github.com/danielgatis/rembg)
to find the people and animals so the background can be left out. You can keep the
background if you want it.

Models are downloaded once on first use into a cache folder in your home directory,
checked against a known checksum, and everything runs offline after that.

## Hardware

It runs on Windows, macOS and Linux, including virtual machines. Everything works on
CPU alone. If you have a GPU or NPU the models can use it, it just depends which
version of onnxruntime you install (only install one of them):

- any computer, CPU: `onnxruntime`
- Mac (Apple GPU and Neural Engine): `onnxruntime`, the Mac build includes CoreML
- Windows with any DirectX 12 GPU (NVIDIA, AMD, Intel): `onnxruntime-directml`
- NVIDIA on Linux or Windows: `onnxruntime-gpu`
- Intel GPU or NPU: `onnxruntime-openvino`
- Snapdragon laptops (Qualcomm NPU): `onnxruntime-qnn`

The CPU, GPU and NPU switches pick where the models run. If the hardware or driver isn't there it says
so and falls back to CPU instead of failing. A built-in device check shows what it
can see. Most VMs have no GPU passthrough, so they'll run on CPU, which works fine,
just slower. Classic mode can use OpenCL for its smoothing step when it's available.

## Using it

Run `huetrace.py` with Python from the project folder. Point `--raw` at a photo or a
folder of photos (folders are searched all the way down), pick a `--mode`, pick
where it runs with `--CPU`, `--GPU` or `--NPU`, and say where the pages go with
`--out`. Add `--verbose` to see which hardware each model actually landed on, how
long each photo took, and full errors if something fails. Each photo comes out as
`<name>__coloring-page.png`.

## Options

- tracing mode: classic or enhanced
- background kept or removed (enhanced)
- amount of detail (classic)
- page size: half-letter (default), letter, A4, A5
- orientation: portrait, landscape, or matched to each photo
- resolution (300 dpi default)
- transparent or white background
- one combined PDF
- a JSON file of per-photo tweaks keyed by file name: crop, detail, background,
  line darkness, and a few tracing thresholds for problem photos

The built-in help lists all of them.

## Requirements

Python 3.9 or newer. Packages are in `requirements.txt`. iPhone HEIC photos need
`pillow-heif`, and enhanced mode needs `onnxruntime` and `rembg`. Classic mode only needs numpy, OpenCV and Pillow.

## License

MIT. The models have their own licenses, Informative Drawings and rembg are both MIT.
