import torch

print("=== CUDA Check ===")
print("PyTorch version:", torch.__version__)
print("torch.cuda.is_available():", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version (build):", torch.version.cuda)
    print("cuDNN enabled:", torch.backends.cudnn.enabled)
    print("cuDNN version:", torch.backends.cudnn.version())
    print("GPU 개수:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f" - Device {i}: {torch.cuda.get_device_name(i)}")
else:
    print("⚠️ 현재 CUDA 사용 불가 (CPU 빌드이거나 드라이버 문제)")
