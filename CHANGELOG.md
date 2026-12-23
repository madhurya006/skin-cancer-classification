# Changelog

## 2026-12-22

- The image, result and graph pages need a login. Before, anyone could open them by typing the address.
- The chosen image is uploaded, so it can come from any folder. Each upload has a private folder that only its owner can open.
- Files that are not images, are too large, or arrive while the model is missing get a clear message.
- Flask's debug mode is off unless `FLASK_DEBUG=1`, personal details are no longer printed, and usernames are unique.
- Replaced the graph page, which came from a website template, with a page written for this project.
- Added tests and a GitHub Actions workflow.

## 2026-12: original look and flow restored

- Back to the original pages (index, userlog, results, graph), test-folder image picker, OpenCV views,
  treatment suggestions and Telegram alerts.
- Kept from the cleanup: hashed passwords (old plain-text passwords are hashed automatically on start-up),
  safe database queries, Telegram token in `.env`, and a model loader that works on current TensorFlow.

## 2026-12: published to GitHub, cleanup and security pass

- Removed hard-coded Telegram bot tokens; Telegram alerts are now optional and set through `.env`.
- Fixed SQL injection in sign-in and sign-up (parameterised queries). Passwords are hashed and sessions are real.
- Real file upload with drag-and-drop. The original form sent only a file name, so it could only classify images already in the `test/` folder.
- Replaced specific treatment and drug suggestions with a "see a dermatologist" next step and a clear disclaimer.
- Training: added data augmentation, class weights, fine-tuning of the last ResNet stage, early stopping, and a metrics export (precision, recall, ROC AUC, confusion matrix).
- Measured the 2024 model on the held-out set: 87.8% accuracy, 0.948 ROC AUC.
- The model loader now also reads Keras 2 `.h5` files on Keras 3 / TensorFlow 2.16+.
- New UI: sign-in, upload, result and metrics pages, plus per-user history.
- Repository slimmed down: the model is a Release asset and the dataset is linked rather than committed.

## 2024: original version

- ResNet-50 transfer-learning classifier (benign vs. malignant) trained on about 9,600 images.
- Flask web app with OpenCV preprocessing views and Telegram notifications.
