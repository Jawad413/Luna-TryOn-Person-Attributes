# Model sources and usage terms

- MediaPipe Image Segmenter: https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter — Selfie Multiclass FP32, 256 × 256. Version 1 download is used (the original PC downloaded `latest`; compare local SHA-256 to confirm equivalence). Review the linked model card and terms.
- OpenVINO face detector: https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/face-detection-retail-0004
- OpenVINO appearance classifier: https://docs.openvino.ai/2023.3/omz_models_model_age_gender_recognition_retail_0013.html — 2023.0 FP32 artifacts; only appearance scores used, not age. Review applicable model terms from Open Model Zoo.
- SegFormer B2 Clothes: https://huggingface.co/mattmdjaga/segformer_b2_clothes — pinned revision `584abc1e1d260e23c0fc627c5217a09b2b461046`, matching the cache revision shown during the original download. The upstream model card lists a separate license (repository metadata: other). Review the linked NVIDIA license, including non-commercial restrictions, before using in a commercial try-on product. Obtain permission or choose a compatible alternative if needed.

No third-party model files or sample photographs are redistributed here. GitHub's ordinary file limit is 100 MiB; the SegFormer safetensors file alone is approximately 104.42 MiB. The downloader obtains files directly from the respective providers. Model licenses remain separate from any license the project owner chooses for the source code. No blanket commercial-use permission is asserted.
