# Before submitting
- [ ] Upload original seed-42 checkpoint, plus seeds 43/44 and U-Net checkpoint(s) if available; set public read access and replace README URL placeholder.
- [ ] Export real test sample with `demo/export_sample.py` and verify dataset redistribution terms.
- [ ] Supply exact Zarr dataset source URL, original preprocessing config, frozen evaluation protocol (with private paths removed), and result CSVs from Drive.
- [ ] Run `python demo/demo.py` from a fresh clone with real weights and sample; verify results/prediction.png.
- [ ] For original notebook 05: setup/model/metric definitions first; cells 14–18 (CNN evaluation/comparison) are inserted early. Cell 14 needs threshold helpers from later sections; cells 17–18 require final test summary. Run these after their dependencies; do not blindly Run All on a fresh Drive. Original notebooks preserved for provenance.
- [ ] Review public repo for private paths, credentials, team names, data licenses. Historical notebooks use shared Colab paths; adjust for your own Drive.
- [ ] Create public GitHub repository, push files, verify anonymous access, submit URL by Friday Dec 18 at 6pm.

`model_training.ipynb` was empty and omitted. No raw datasets or trained weights were provided. U-Net is implemented in notebooks 02/03 and `src/model.py`; the primary portable demo is the three-channel Dilated ResNet.
