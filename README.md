# NeuroScan
[Open the MRI classification demo](https://samson-lgs.github.io/NeuroScan/) or download index.html and open it offline. Choose a built-in example or a de-identified project image, select a classifier and open View calculation. Processing runs locally. Educational use only. Any decodable image can get a label, even when the model has little support for it. This cannot diagnose or exclude a tumor.

## Live predictions
The interface displays the highest-scoring class. Tied scores use class order, except that a three-way KNN tie uses the closest neighbor. Scores are model outputs, not clinical probabilities. The original report, Colab and original run tables retain their historical results using independent binary labels. Those scores cannot be compared directly to this top-class check.

Correct top-class predictions by true folder label from verify.cjs

| Model | Glioma /162 | Meningioma /164 | No Tumor /200 | Pituitary /175 | Total /701 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extra Trees |152|153|200|172|677|
| Random Forest |151|151|200|172|674|
| Decision Tree |148|134|186|148|616|
| MLP |140|63|183|167|553|
| Compact KNN |157|106|183|175|621|

90 of the test files also occur in training by byte hash. These results may overstate performance on unseen scans. No independent patient-level validation was performed. JPEG decoding can vary by browser. The MLP reached its iteration limit.

## Implementation and verification
index.html contains the HTML, CSS, JavaScript and serialized model data. All models start with nearest-neighbor resizing to 160 by 160 RGB. Trees and MLP use 76,800 normalized values. Compact KNN averages channels, applies a seeded signed projection to 512 quantized values and searches all 5,268 training rows by Euclidean distance. This changes the distance metric relative to full RGB KNN and allows new uploads without selecting a training folder.

Use the [project dataset](https://www.kaggle.com/datasets/masumhasan/brain-tumor-mri-dataset) under Desktop/Brain-tumor-dataset in your home directory with Training, Validation and Testing folders containing glioma, meningioma, notumor and pituitary. Raw folders are excluded.

With modern Node on Windows, run npm install --no-save sharp linkedom then node verify.cjs for the full test set and node ui.cjs for simulated upload, tab and dialog checks. Tests use Sharp to decode JPEG files.

Optional training exports with Python, NumPy, Pillow, scikit-learn and threadpoolctl, run in order from this folder

1. python train.py
2. python other.py MLP KNN
3. python robust_data.py
4. python compact.py

These scripts create local datasets and model exports. The bundled HTML already includes fitted parameters. The compact script records strict majority metrics before the live tie rule. Use verify.cjs for the deployed rule. Keep generated training files private.
