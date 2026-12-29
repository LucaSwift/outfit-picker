# On-device cut-out

These files find the garment in a photo without sending it anywhere.

- `model-*.bin`: U-2-Net salient object model by Xuebin Qin et al. (Apache-2.0), 8-bit "silueta" build from [rembg](https://github.com/danielgatis/rembg) (MIT), split into parts.
- `runtime-*.bin`, `ort.mjs`: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.31.1 (MIT), split into parts.
- `worker.js`: runs the model and cleans up the edge.
