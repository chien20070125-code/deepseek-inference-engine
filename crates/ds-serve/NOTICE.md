# NOTICE for ds-serve

Written from scratch where nothing is said. Ported, or written after another program's behaviour:

| file | from | what |
|---|---|---|
| `src/api.rs`, `src/http.rs`, `src/metrics.rs` | Strata `serve/server.py`, `serve/logit_bias.py`, `serve/prometheus.py` (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors) | field rules, error texts, reply shapes |
| `src/template_ds.rs` | Strata DSV41 `serve/frontend.py`, `serve/dsml.py`, `serve/server.py` (MIT, as above); the chat template of the DeepSeek-V4.1 model pack | request conversion, order of tool results and late system turns, stable tool order, literal marking, `tool_choice`; the text for tools |
| `src/parse_ds.rs` | Strata `serve/frontend.py` (OutputParser), `serve/dsml.py` (MIT, as above) | how a reply is split; part of the test inputs in `tests/fixtures/parse_ds.golden` |
| `src/control.rs` | Strata DSV41 `serve/server.py`, `serve/frontend.py`, `serve/dsml.py` (MIT, as above) | thinking budgets, loop detection, stop strings, hold-back rules |
| `src/picture.rs` | Strata `serve/ds_pictures.py` (MIT, as above); behaviour of Pillow (MIT-CMU; Resample.c, BmpImagePlugin.py, GifImagePlugin.py, Image.py) and of CPython's `b64decode` | size rule, limits and checks; resampling, BMP and GIF reading, EXIF orientation, base64 |
| `tests/fixtures/template_ds/shipped.json` | Strata DSV41 `serve/fixtures/deepseek41/golden.json` (MIT, as above) | requests and ids |
