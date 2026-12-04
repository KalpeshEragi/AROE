# Run intake

This package describes each input and checks the first supported upload format.

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks the intake package. |
| `models.py` | Defines distinct question and PDF item records, the accepted run response, and the stored manifest with the original question. |
| `validation.py` | Defines intake errors and checks the question and upload signature. |
| `README.md` | Explains the intake files and functions. |

| Function | What it does |
| --- | --- |
| `describe_question()` | Rejects a blank question, assigns an item ID, and counts its characters and UTF-8 bytes. |
| `require_pdf()` | Checks the initial PDF signature and rewinds the upload for copying. PDF parsing belongs to Module 4. |
