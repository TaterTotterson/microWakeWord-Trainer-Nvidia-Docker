- **Fixed speech QA failing with a missing `SessionOptions` error.** The Trainer now verifies that ONNX Runtime can create session options and exposes the CUDA provider before startup.
- **Repairs existing recorder environments automatically.** If overlapping CPU and GPU packages left files missing, the Trainer reinstalls the GPU package. Keep your existing `/data` mount when updating to preserve recordings, datasets, and trained models.

This fix applies to the standard NVIDIA and Blackwell Docker images.
