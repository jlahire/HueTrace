import platform
import sys

GPU = [
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
    "DmlExecutionProvider",
    ("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndGPU"}),
    ("OpenVINOExecutionProvider", {"device_type": "GPU"}),
]
NPU = [
    ("QNNExecutionProvider", {"backend_path": "QnnHtp.dll" if platform.system() == "Windows" else "libQnnHtp.so"}),
    ("OpenVINOExecutionProvider", {"device_type": "NPU"}),
    "VitisAIExecutionProvider",
    ("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndNeuralEngine"}),
]

_device = "cpu"
_said = set()
verbose = False


def use(device):
    global _device
    _device = device


def current():
    return _device


def available():
    try:
        import onnxruntime as ort
        return ort.get_available_providers()
    except ImportError:
        return []


def providers():
    have = set(available())
    order = {"gpu": GPU, "npu": NPU, "auto": GPU + NPU}.get(_device, [])
    picked = [p for p in order if (p[0] if isinstance(p, tuple) else p) in have]
    if _device in ("gpu", "npu") and not picked:
        note(f"no {_device.upper()} backend found in onnxruntime ({', '.join(sorted(have)) or 'none'}), using CPU", True)
    return picked + ["CPUExecutionProvider"]


def note(msg, always=False):
    if (always or verbose) and msg not in _said:
        _said.add(msg)
        print(msg, file=sys.stderr, flush=True)


def session(path):
    import onnxruntime as ort
    provs = providers()
    try:
        s = ort.InferenceSession(str(path), providers=provs)
    except Exception as e:
        if provs == ["CPUExecutionProvider"]:
            raise
        note(f"{provs[0]} failed ({e}), using CPU", True)
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    note(f"line model on {s.get_providers()[0]}")
    return s


def rembg_session(name):
    from rembg import new_session
    provs = providers()
    try:
        s = new_session(name, providers=provs)
    except Exception as e:
        if provs == ["CPUExecutionProvider"]:
            raise
        note(f"cutout model failed on {provs[0]} ({e}), using CPU", True)
        s = new_session(name, providers=["CPUExecutionProvider"])
    note(f"cutout model on {s.inner_session.get_providers()[0]}")
    return s


def opencl():
    import cv2
    if _device == "cpu" or not cv2.ocl.haveOpenCL():
        return False
    cv2.ocl.setUseOpenCL(True)
    return cv2.ocl.useOpenCL()


def report():
    import cv2
    print(f"python      {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    print(f"onnxruntime {', '.join(available()) or 'not installed'}")
    gpu = [p[0] if isinstance(p, tuple) else p for p in GPU]
    npu = [p[0] if isinstance(p, tuple) else p for p in NPU]
    have = available()
    print(f"gpu         {', '.join(p for p in gpu if p in have) or 'none'}")
    print(f"npu         {', '.join(p for p in npu if p in have) or 'none'}")
    if cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(True)
        print(f"opencl      {cv2.ocl.Device.getDefault().name()}")
    else:
        print("opencl      none")
