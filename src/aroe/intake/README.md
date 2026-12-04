# Run intake

This package describes inputs, validates their format, and keeps the accepted originals together.

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks the intake package. |
| `models.py` | Defines distinct question and PDF item records, the accepted run response, and the stored manifest with the original question. |
| `validation.py` | Defines intake errors and checks the question and upload signature. |
| `storage.py` | Writes accepted runs and provides access to their original inputs. |
| `README.md` | Explains the intake files and functions. |

| Function | What it does |
| --- | --- |
| `describe_question()` | Rejects a blank question, assigns an item ID, and counts its characters and UTF-8 bytes. |
| `require_pdf()` | Checks the initial PDF signature and rewinds the upload for copying. PDF parsing belongs to Module 4. |
| `RunStore.__init__()` | Resolves the run directory and records configured upload limits. |
| `RunStore.accept()` | Stages the files and manifest together, then publishes the finished run directory. A rejected run's staged data is cleaned up. |
| `RunStore._save_pdf()` | Checks the signature and copies the upload under its item ID, enforcing the byte limit as it writes. |
| `RunStore.load_manifest()` | Reopens the original question and item records by run ID. |
| `RunStore.open_pdf()` | Opens an original PDF by run and item ID. The caller closes the returned stream. |
