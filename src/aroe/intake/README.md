# Run intake

This package describes inputs, validates their format, and keeps the accepted originals together.

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks the intake package. |
| `models.py` | Defines typed input records, the accepted run response, and the stored manifest with the original question. |
| `validation.py` | Checks question and attachment formats and gathers lightweight metadata. |
| `mp4.py` | Checks MP4 container structure and track types. |
| `storage.py` | Writes accepted runs and provides access to their original inputs. |
| `README.md` | Explains the intake files and functions. |

| Function | What it does |
| --- | --- |
| `describe_question()` | Rejects a blank question, assigns an item ID, and counts its characters and UTF-8 bytes. |
| `describe_attachment()` | Identifies the stored bytes, validates the supported format, and returns a typed item. |
| `inspect_mp4()` | Checks for an MP4-compatible container and a video track and reports whether it contains audio. |
| `RunStore.__init__()` | Resolves the run directory and records configured upload limits. |
| `RunStore.accept()` | Stages the files and manifest together, then publishes the finished run directory. A rejected run's staged data is cleaned up. |
| `RunStore._save_attachment()` | Copies the upload within the configured byte limit, validates it, and stores it under its item ID and detected extension. |
| `RunStore.load_manifest()` | Reopens the original question and item records by run ID. |
| `RunStore.open_pdf()` | Opens an original PDF by run and item ID. The caller closes the returned stream. |
| `RunStore.open_attachment()` | Uses the run manifest to open an original attachment by item ID. The caller closes the returned stream. |

| Input | Intake metadata |
| --- | --- |
| Question text | Characters and UTF-8 bytes |
| PDF | Recognized PDF header |
| WAV | Channels, sample rate, and duration for supported PCM WAV |
| PNG or JPEG | Image dimensions |
| MP4 video | Video track present and whether an audio track is present |
| CSV | Record and column counts for rectangular UTF-8 CSV. Record count includes a header when supplied. |

PDF and media uploads are identified from file bytes. CSV uses the `.csv` filename as a hint and checks the content. Intake validates structure and preserves originals for later processing.
