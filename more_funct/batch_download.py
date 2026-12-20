"""Download of several output files: one .zip archive or separate files."""

import base64
import json
import time
import uuid
import zipfile
from io import BytesIO

import streamlit as st
import streamlit.components.v1 as components

from more_funct.download_log import log_download

# Pause before a file is built after a click on its download button. A value
# that was still being edited is only sent to the app by that same click.
EDIT_SETTLE_SECONDS = 0.6

# Between two separate downloads: browsers drop some that start all at once.
DOWNLOAD_INTERVAL_MS = 350


def read_batch(uploaded_files, load, is_valid):
    """``load`` every upload; returns a list of ``(uploaded file, loaded data)``.

    The parsers' own messages are shown only if a file cannot be read. Such
    files are named in an error and left out.
    """
    messages = st.empty()
    with messages.container():
        loaded = [(f, load(f)) for f in uploaded_files]
    failed = [f.name for f, data in loaded if not is_valid(data)]
    if failed:
        st.error("Could not be read and will be left out: " + ", ".join(f"`{n}`" for n in failed))
    else:
        messages.empty()
    return [(f, data) for f, data in loaded if is_valid(data)]


def _unique_names(names):
    """Same names, with _2, _3, ... added where one occurs again."""
    used, result = set(), []
    for name in names:
        stem, dot, extension = name.rpartition('.')
        candidate, n = name, 2
        while candidate in used:
            candidate, n = f"{stem}_{n}{dot}{extension}", n + 1
        used.add(candidate)
        result.append(candidate)
    return result


def _start_downloads_html(contents, mime):
    """Page whose script saves every ``(name, bytes)`` as a file of its own.

    Streamlit's download button gives one file per click. The random token
    keeps a page that is drawn twice from downloading everything twice.
    """
    files = json.dumps([[name, base64.b64encode(data).decode("ascii")] for name, data in contents])
    files = files.replace("<", "\\u003c")  # a file name must not close the script
    return f"""<script>
    (function () {{
        const token = "xrd-{uuid.uuid4().hex}", files = {files};
        try {{
            if (window.parent[token]) return;
            window.parent[token] = true;
        }} catch (e) {{ /* other origin: cannot be checked */ }}
        files.forEach(([name, data], i) => setTimeout(() => {{
            const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
            const link = document.createElement("a");
            link.href = URL.createObjectURL(new Blob([bytes], {{type: {json.dumps(mime)}}}));
            link.download = name;
            document.body.appendChild(link);
            link.click();
        }}, i * {DOWNLOAD_INTERVAL_MS}));
    }})();
    </script>"""


def batch_download(files, zip_name, tool, key, mime="text/plain", edit_zip_name=True,
                   zip_label="📦 Download All (.zip)"):
    """Download button for several files, with an "As .zip" checkbox (default).

    Unchecked, one click saves every file separately. ``files`` is a list of
    ``(file name, function returning its content)``. The content is built on
    the click, always with the latest settings.
    """
    if not files:
        return
    names = _unique_names([name for name, _ in files])
    live = st.session_state.setdefault(f"batch_files_{key}", {})
    live["files"] = dict(zip(names, (build for _, build in files)))

    def _contents():
        for name, build in live["files"].items():
            content = build()
            yield name, content.encode("utf-8") if isinstance(content, str) else content

    def _build_zip():
        time.sleep(EDIT_SETTLE_SECONDS)
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name, content in _contents():
                archive.writestr(name, content)
        return buffer.getvalue()

    if edit_zip_name:
        name_col, check_col = st.columns([2, 1], vertical_alignment="bottom")
    else:
        name_col, check_col = None, st
    as_zip = check_col.checkbox(
        "As .zip", value=True, key=f"batch_as_zip_{key}",
        help="Checked: one .zip archive. Unchecked: every file is downloaded separately; "
             "the browser may ask once to allow multiple downloads.")
    if name_col:
        zip_name = name_col.text_input("Enter filename for the .zip download:", zip_name,
                                       key=f"batch_zip_name_{key}", disabled=not as_zip)
        if not zip_name.lower().endswith('.zip'):
            zip_name += '.zip'

    if as_zip:
        st.download_button(zip_label, data=_build_zip, file_name=zip_name, mime="application/zip",
                           type="primary", width='stretch', key=f"batch_zip_{key}",
                           on_click=log_download, args=(tool,))
        return

    def _request():
        live["requested"] = True
        log_download(tool)

    # The key names the download style of ui_style.
    st.button(f"⬇️ Download {len(names)} separate files", type="primary", width='stretch',
              key=f"batch_separate_{key}", on_click=_request)
    if live.get("requested"):
        time.sleep(EDIT_SETTLE_SECONDS)
        # A late table edit restarts the script here, before anything is built.
        with st.spinner("Preparing files…"):
            live["page"] = _start_downloads_html(list(_contents()), mime)
        live["requested"] = False
        live["until"] = time.time() + 2 + len(names) * DOWNLOAD_INTERVAL_MS / 1000
    # Kept on the page until its downloads have started, whatever is clicked.
    if time.time() < live.get("until", 0):
        if hasattr(st, "iframe"):
            st.iframe(live["page"], height=1)
        else:
            components.html(live["page"], height=1)
    else:
        live.pop("page", None)
