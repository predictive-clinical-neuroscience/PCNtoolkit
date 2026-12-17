"""Download pretrained normative models and correlation matrices.

The files live on a public SURFdrive share, laid out as::

    models/<modality>/<measure>/<name>/<version>/<name>.zip
    correlation_matrices/<modality>/<measure>/<name>/<version>/<name>.zip

The link to that share is not stored in the code. It is read from a small
index file on GitHub (``INDEX_URL``), so the storage can move without a new
PCNtoolkit release.
"""

from __future__ import annotations

import base64
import difflib
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from http.client import HTTPResponse
from typing import Literal

import pandas as pd
from filelock import FileLock
from packaging.version import InvalidVersion, Version

from pcntoolkit.util.output import Messages, Output, Warnings
from pcntoolkit.util.paths import get_default_save_dir

# Every installed PCNtoolkit version reads this URL, so it must never change.
INDEX_URL = (
    "https://raw.githubusercontent.com/predictive-clinical-neuroscience/"
    "PCNtoolkit/dev/pcntoolkit/dataio/pretrained_models.json"
)
MODELS = "models"
CORRELATION_MATRICES = "correlation_matrices"
_CHUNK_SIZE = 1024 * 1024


class ModelNotFoundError(LookupError):
    """No pretrained model or correlation matrix has the requested name."""


class VersionNotFoundError(LookupError):
    """The pretrained model exists, but not in the requested version."""


def list_models(
    category: Literal["all", "models", "correlation_matrices"] = "all",
) -> pd.DataFrame:
    """List the pretrained models and/or correlation matrices on SURFdrive.

    Parameters
    ----------
    category : {"all", "models", "correlation_matrices"}, default "all"
        What to list: both, only the normative models, or only the
        correlation matrices.

    Returns
    -------
    pd.DataFrame
        One row per model, with columns:
        - ``category`` (``"models"`` or ``"correlation_matrices"``)
        - ``modality`` (e.g. ``"anat"``)
        - ``measure`` (e.g. ``"thickness"``)
        - ``name``

    Raises
    ------
    ValueError
        If ``category`` is not one of the values above.
    """
    categories = {
        "all": (MODELS, CORRELATION_MATRICES),
        MODELS: (MODELS,),
        CORRELATION_MATRICES: (CORRELATION_MATRICES,),
    }
    if category not in categories:
        raise ValueError(
            Output.error(
                "category must be one of {options}, not '{category}'.",
                options=", ".join(categories),
                category=category,
            )
        )
    root, token, _ = _turn_link_into_webdav(_load_index())
    rows = [
        {"category": k, "modality": modality, "measure": measure, "name": name}
        for k in categories[category]
        for modality, measure, name in _catalog(root, token, k)
    ]
    return pd.DataFrame(rows, columns=["category", "modality", "measure", "name"])


def fetch_model(
    name: str, version: str | None = None, save_dir: str | None = None
) -> str:
    """Download a pretrained normative model and return its folder.

    The model is saved to ``<save_dir>/<model name>/<version>/``. If that folder
    already exists, nothing is downloaded.

    Parameters
    ----------
    name : str
        Model name
    version : str | None
        Version to download, e.g. ``"1.0"``. Defaults to the latest version.
    save_dir : str | None
        Folder to save models in. Defaults to the PCNtoolkit save folder,
        ``~/.pcntoolkit/saves`` (or ``$PCN_HOME_DIR/saves``).

    Returns
    -------
    str
        Path to pass to ``NormativeModel.load``.

    Raises
    ------
    ModelNotFoundError
        If no model has this name.
    VersionNotFoundError
        If the model has no such version.

    Examples
    --------
    >>> from pcntoolkit import NormativeModel, fetch_model
    >>> path = fetch_model("meas-thickness_atlas-DES_alg-BLRw", version="1.1")
    >>> model = NormativeModel.load(path)
    """
    return _fetch(name, version, save_dir, MODELS)


def fetch_correlation_matrix(
    name: str, version: str | None = None, save_dir: str | None = None
) -> str:
    """Download pretrained correlation matrices and return their folder.

    The matrices are saved to ``<save_dir>/<name>/<version>/``. If that
    folder already exists, nothing is downloaded.

    Parameters
    ----------
    name : str
        Name of the correlation matrices.
    version : str | None
        Version to download, e.g. ``"1.0"``. Defaults to the latest version.
    save_dir : str | None
        Folder to save them in. Defaults to the PCNtoolkit save folder,
        ``~/.pcntoolkit/saves`` (or ``$PCN_HOME_DIR/saves``).

    Returns
    -------
    str
        Path to pass to ``CorrelationMatrix.load``.

    Raises
    ------
    ModelNotFoundError
        If nothing has this name.
    VersionNotFoundError
        If there is no such version.
    """
    return _fetch(name, version, save_dir, CORRELATION_MATRICES)


# ----------------------------- private helpers -----------------------------


def _fetch(name: str, version: str | None, save_dir: str | None, category: str) -> str:
    """Resolve name and version, then download unless already saved.

    Parameters
    ----------
    name : str
        Requested name, possibly an old name.
    version : str | None
        Requested version, or None for the latest.
    save_dir : str | None
        Folder to save in, or None for the default save folder.
    category : str
        ``MODELS`` or ``CORRELATION_MATRICES``.

    Returns
    -------
    str
        The ``<save_dir>/<name>/<version>`` folder.
    """
    index = _load_index()
    root, token, share_link = _turn_link_into_webdav(index)
    name = _handle_renames(name, index.get("renamed", {}))
    folder = _find_folder(root, token, category, name)
    versions = _list_versions(root, token, folder)
    version = _choose_version(name, version, versions, f"{share_link}?dir=/{folder}")

    target = os.path.join(save_dir or get_default_save_dir(), name, version)
    if os.path.isdir(target):
        return target

    if save_dir is None:
        Output.print(Messages.NO_SAVE_DIR_SPECIFIED, save_dir=target)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    # Parallel jobs fetching the same model wait here instead of downloading twice.
    with FileLock(target + ".lock"):
        if not os.path.isdir(target):
            _download_version(
                root, token, f"{folder}/{version}", name, category, target
            )
    return target


def _load_index() -> dict:
    """Download the index with the storage link and the renamed models.

    Returns
    -------
    dict
        The parsed index.

    Raises
    ------
    RuntimeError
        If the index has no storage link.
    """
    with urllib.request.urlopen(INDEX_URL, timeout=60) as response:
        index = json.load(response)
    if not index.get("storage"):
        raise RuntimeError(
            Output.error(
                "The pretrained model index at {url} has no storage link.",
                url=INDEX_URL,
            )
        )
    return index


def _turn_link_into_webdav(index: dict) -> tuple[str, str, str]:
    """Turn the share link in the index into a WebDAV address and token.

    A public share ``https://<host>/s/<token>`` can be read without logging
    in at ``https://<host>/public.php/webdav``, with the token as user name.

    Parameters
    ----------
    index : dict
        The index from ``_load_index``.

    Returns
    -------
    tuple[str, str, str]
        WebDAV root URL, share token, and the share link itself.
    """
    share_link = index["storage"].rstrip("/")
    parsed = urllib.parse.urlparse(share_link)
    token = parsed.path.split("/")[-1]
    return f"{parsed.scheme}://{parsed.netloc}/public.php/webdav", token, share_link


def _handle_renames(name: str, renamed: dict[str, str]) -> str:
    """Follow renames (``a -> b -> c``) to the current name.

    Parameters
    ----------
    name : str
        Requested name.
    renamed : dict[str, str]
        Old name to new name.

    Returns
    -------
    str
        Current name.
    """
    current = name
    seen = {name}
    while current in renamed and renamed[current] not in seen:
        current = renamed[current]
        seen.add(current)
    if current != name:
        Output.warning(Warnings.RENAMED, old_name=name, new_name=current)
    return current


def _catalog(root: str, token: str, category: str) -> list[tuple[str, str, str]]:
    """List (modality, measure, name) of everything under ``category``.

    Parameters
    ----------
    root : str
        WebDAV root URL.
    token : str
        Share token.
    category : str
        ``MODELS`` or ``CORRELATION_MATRICES``.

    Returns
    -------
    list[tuple[str, str, str]]
        One (modality, measure, name) triple per model.
    """
    return [
        (modality, measure, name)
        for modality in _list(root, token, category)
        for measure in _list(root, token, f"{category}/{modality}")
        for name in _list(root, token, f"{category}/{modality}/{measure}")
    ]


def _find_folder(root: str, token: str, category: str, name: str) -> str:
    """Find ``<category>/<modality>/<measure>/<name>`` on the storage.

    Parameters
    ----------
    root : str
        WebDAV root URL.
    token : str
        Share token.
    category : str
        ``MODELS`` or ``CORRELATION_MATRICES``.
    name : str
        Model name.

    Returns
    -------
    str
        The folder path relative to the share.

    Raises
    ------
    ModelNotFoundError
        If no folder has this name, or more than one does.
    """
    catalog = _catalog(root, token, category)
    folders = [
        f"{category}/{modality}/{measure}/{n}"
        for modality, measure, n in catalog
        if n == name
    ]
    if len(folders) > 1:
        raise ModelNotFoundError(
            Output.error(
                "'{name}' exists in more than one place: {folders}.",
                name=name,
                folders=folders,
            )
        )
    if not folders:
        close = difflib.get_close_matches(name, [n for _, _, n in catalog], n=3)
        suggestion = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ModelNotFoundError(
            Output.error(
                "No pretrained {category} called '{name}'.{suggestion} "
                "Run list_models() to see all names.",
                category=category.replace("_", " "),
                name=name,
                suggestion=suggestion,
            )
        )
    return folders[0]


def _list_versions(root: str, token: str, folder: str) -> list[str]:
    """List the version folders, oldest first.

    Parameters
    ----------
    root : str
        WebDAV root URL.
    token : str
        Share token.
    folder : str
        Model folder relative to the share.

    Returns
    -------
    list[str]
        Version names, sorted as numbers so that 1.10 comes after 1.9.
    """
    versions = []
    for entry in _list(root, token, folder):
        try:
            Version(entry)
            versions.append(entry)
        except InvalidVersion:
            # Skips CHANGES.md and other files next to the version folders.
            continue
    return sorted(versions, key=Version)


def _choose_version(
    name: str, version: str | None, versions: list[str], folder_url: str
) -> str:
    """Pick the requested version, or the latest if none was requested.

    Parameters
    ----------
    name : str
        Model name, for messages.
    version : str | None
        Requested version.
    versions : list[str]
        Available versions, oldest first.
    folder_url : str
        Browser link to the model folder, for the error message.

    Returns
    -------
    str
        The version folder name.

    Raises
    ------
    VersionNotFoundError
        If the requested version does not exist.
    """
    if version is None and versions:
        Output.print(
            "No version given for {name}. Using the latest version, {version}.",
            name=name,
            version=versions[-1],
        )
        return versions[-1]
    try:
        # Version("1") == Version("1.0"), so "1" finds the folder "1.0".
        match = [v for v in versions if Version(v) == Version(str(version))]
    except InvalidVersion:
        match = []
    if not match:
        raise VersionNotFoundError(
            Output.error(
                "{name} has no version {version}. Available versions: {versions}. "
                "See CHANGES.md in {folder_url} for what changed.",
                name=name,
                version=version,
                versions=", ".join(versions) or "none",
                folder_url=folder_url,
            )
        )
    if match[0] != versions[-1]:
        Output.warning(
            "{name}: version {latest} is available. You asked for version {version}.",
            name=name,
            latest=versions[-1],
            version=match[0],
        )
    return match[0]


def _download_version(
    root: str, token: str, path: str, name: str, category: str, target: str
) -> None:
    """Download, unzip and check one version, then move it to ``target``.

    Everything happens in a temporary folder next to ``target``, so a failed
    download leaves nothing behind and the final move is instant.

    Parameters
    ----------
    root : str
        WebDAV root URL.
    token : str
        Share token.
    path : str
        Version folder relative to the share.
    name : str
        Model name; the zip is ``<name>.zip``.
    category : str
        ``MODELS`` or ``CORRELATION_MATRICES``.
    target : str
        Final folder.

    Raises
    ------
    RuntimeError
        If the zip does not contain a model or correlation matrices.
    """
    tmp = tempfile.mkdtemp(prefix=".download_", dir=os.path.dirname(target))
    try:
        zip_path = os.path.join(tmp, f"{name}.zip")
        _download(_url(root, f"{path}/{name}.zip"), token, zip_path, "Downloading")
        extracted = os.path.join(tmp, "extracted")
        _unzip(zip_path, extracted)
        os.remove(zip_path)

        content = _find_unzipped_root(extracted)
        if category == MODELS:
            expected = "model/normative_model.json"
            ok = os.path.isfile(os.path.join(content, "model", "normative_model.json"))
        else:
            expected = ".csv files"
            ok = any(f.endswith(".csv") for f in os.listdir(content))
        if not ok:
            raise RuntimeError(
                Output.error(
                    "The downloaded archive for {name} has no {expected}.",
                    name=name,
                    expected=expected,
                )
            )

        try:
            _download(
                _url(root, f"{path}/README.md"),
                token,
                os.path.join(content, "README.md"),
            )
        except urllib.error.HTTPError as error:
            # A missing README should not block getting the model.
            if error.code != 404:
                raise
        os.replace(content, target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _find_unzipped_root(folder: str) -> str:
    """Step into the single top folder, if the zip wrapped everything in one.

    Parameters
    ----------
    folder : str
        Folder the zip was extracted to.

    Returns
    -------
    str
        Folder that holds ``model/`` (models) or the CSVs (corrmats).
    """
    entries = os.listdir(folder)
    if len(entries) == 1 and entries[0] != "model":
        inner = os.path.join(folder, entries[0])
        if os.path.isdir(inner):
            return inner
    return folder


# ---------------------------- WebDAV helpers ----------------------------


def _url(root: str, path: str) -> str:
    """Join the WebDAV root and a share path, escaping special characters.

    Parameters
    ----------
    root : str
        WebDAV root URL.
    path : str
        Path relative to the share.

    Returns
    -------
    str
        Full URL.
    """
    return f"{root}/{urllib.parse.quote(path)}"


def _open(
    url: str, token: str, method: str = "GET", headers: dict[str, str] | None = None
) -> HTTPResponse:
    """Send a request to the public share.

    Parameters
    ----------
    url : str
        Full URL.
    token : str
        Share token, sent as user name with an empty password.
    method : str
        HTTP method.
    headers : dict[str, str] | None
        Extra headers.

    Returns
    -------
    HTTPResponse
        The open response.
    """
    auth = base64.b64encode(f"{token}:".encode()).decode()
    request = urllib.request.Request(
        url,
        method=method,
        headers={"Authorization": f"Basic {auth}", **(headers or {})},
    )
    return urllib.request.urlopen(request, timeout=60)


def _list(root: str, token: str, path: str) -> list[str]:
    """List the names of the files and folders inside a share folder.

    Parameters
    ----------
    root : str
        WebDAV root URL.
    token : str
        Share token.
    path : str
        Folder relative to the share.

    Returns
    -------
    list[str]
        Names of the entries; empty if the folder does not exist.
    """
    url = _url(root, path) + "/"
    try:
        # Depth 1: list only the folder's direct contents.
        with _open(url, token, "PROPFIND", {"Depth": "1"}) as response:
            tree = ET.fromstring(response.read())
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return []
        raise
    own_path = urllib.parse.unquote(urllib.parse.urlparse(url).path).rstrip("/")
    names = []
    for href in tree.iter("{DAV:}href"):
        entry = urllib.parse.unquote(urllib.parse.urlparse(href.text or "").path)
        entry = entry.rstrip("/")
        # The listing includes the folder itself; skip it.
        if entry != own_path:
            names.append(entry.split("/")[-1])
    return names


def _download(url: str, token: str, dest: str, label: str | None = None) -> None:
    """Download a file, showing a progress bar if ``label`` is given.

    Parameters
    ----------
    url : str
        Full URL.
    token : str
        Share token.
    dest : str
        File to write.
    label : str | None
        Text in front of the progress bar; None shows no bar.

    Raises
    ------
    OSError
        If fewer bytes arrived than the server announced.
    """
    with _open(url, token) as response, open(dest, "wb") as f:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(_CHUNK_SIZE):
            f.write(chunk)
            done += len(chunk)
            if label:
                _show_progress(label, done, total)
    if total and done != total:
        raise OSError(
            Output.error(
                "Download of {url} stopped after {done} of {total} bytes. "
                "Please try again.",
                url=url,
                done=done,
                total=total,
            )
        )


# ---------------------------- Zip helpers ----------------------------


def _unzip(zip_path: str, dest: str) -> None:
    """Extract a zip, showing a progress bar.

    Parameters
    ----------
    zip_path : str
        Zip file.
    dest : str
        Folder to extract to.
    """
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        total = sum(m.file_size for m in members)
        done = 0
        for member in members:
            # ZipFile.extract drops ".." and absolute paths, so files stay in dest.
            archive.extract(member, dest)
            done += member.file_size
            _show_progress("Unzipping  ", done, total)


def _show_progress(label: str, done: int, total: int) -> None:
    """Redraw a one-line progress bar in place.

    Parameters
    ----------
    label : str
        Text in front of the bar.
    done : int
        Bytes processed so far.
    total : int
        Total bytes; 0 if unknown.
    """
    width = 30
    if total:
        filled = width * done // total
        bar = "#" * filled + "." * (width - filled)
        text = f"\r{label} [{bar}] {done / 1e6:,.0f} / {total / 1e6:,.0f} MB"
    else:
        text = f"\r{label} {done / 1e6:,.0f} MB"
    sys.stderr.write(text)
    if total and done >= total:
        sys.stderr.write("\n")
    sys.stderr.flush()
