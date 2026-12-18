"""Update the "Usage and impact" page. Run at each release.

Fetches, per year, the publications that cite PCNtoolkit (OpenAlex) and
the downloads from PyPI (ClickPy). Rewrites the "Publications" and
"Downloads" bar charts between the markers in
``doc/getting_started/usage_and_impact.rst``.

Usage: ``python doc/usage_and_impact.py``
"""

import datetime
import json
import re
import urllib.request
from pathlib import Path

PAGE = Path(__file__).parent / "getting_started" / "usage_and_impact.rst"
FIRST_YEAR = 2022
# Works citing Rutherford et al. 2022 (v0.x) or de Boer et al. 2026 (v1.x).
PUBLICATIONS_URL = (
    "https://api.openalex.org/works?filter=cites:W4281649265|W7130399879,"
    "type:article|preprint|review|dissertation|book-chapter|conference-paper"
    "&group_by=publication_year"
)
# Named installers only: drops servers that copy every package, and CI runs.
DOWNLOADS_SQL = """
SELECT toString(toYear(date)) AS year, count() AS n FROM pypi.pypi
WHERE project = 'pcntoolkit' AND ci != 'true'
  AND installer IN ('pip', 'uv', 'poetry', 'pdm', 'pipenv')
GROUP BY year FORMAT JSON
"""


def fetch_publications() -> dict[str, int]:
    """Return the number of publications citing PCNtoolkit per year."""
    with urllib.request.urlopen(PUBLICATIONS_URL, timeout=30) as response:
        groups = json.load(response)["group_by"]
    return {g["key"]: g["count"] for g in groups}


def fetch_downloads() -> dict[str, int]:
    """Return the number of PyPI downloads of pcntoolkit per year."""
    request = urllib.request.Request(
        "https://sql-clickhouse.clickhouse.com/",
        data=DOWNLOADS_SQL.encode(),
        # Public read-only account of ClickHouse's SQL playground.
        headers={"X-ClickHouse-User": "demo", "X-ClickHouse-Key": ""},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return {row["year"]: int(row["n"]) for row in json.load(response)["data"]}


def bars(title: str, description: str, counts: dict[str, int]) -> str:
    """Render a section heading, a sentence and a yearly bar chart.

    Parameters
    ----------
    title : str
        Section heading, e.g. ``"Downloads (22,819)"``.
    description : str
        One RST sentence shown under the heading.
    counts : dict
        Year (as string) to count.

    Returns
    -------
    str
        RST text; the bars are HTML styled by ``.pcn-bar`` in custom.css.
    """
    this_year = str(datetime.date.today().year)
    rows = []
    for year in sorted(counts):
        label = f"{year} (to date)" if year == this_year else year
        width = 100 * counts[year] / max(counts.values())
        rows.append(
            f'   <div class="pcn-bar"><span>{label}</span>'
            f'<span class="pcn-bar-fill" style="width: {width:.0f}%"></span>'
            f"<span>{counts[year]:,}</span></div>"
        )
    rows = ['   <div class="pcn-bars">', *rows, "   </div>"]
    return "\n".join(
        [title, "-" * len(title), "", description, "", ".. raw:: html", "", *rows, ""]
    )


def main() -> None:
    """Fetch the numbers and rewrite the marked sections of the page."""
    # Same years in both charts; a year without data shows as 0.
    years = [str(y) for y in range(FIRST_YEAR, datetime.date.today().year + 1)]
    publications, downloads = (
        {y: counts.get(y, 0) for y in years}
        for counts in (fetch_publications(), fetch_downloads())
    )
    # Keys match the ".. <key>-start" / ".. <key>-end" markers in the page.
    sections = {
        "updated": f"*Updated on {datetime.date.today():%d %B %Y}.*\n",
        "publications": bars(
            f"Publications ({sum(publications.values()):,})",
            "Papers and preprints that cite `Rutherford et al. (2022) "
            "<https://www.nature.com/articles/s41596-022-00696-5>`__ or "
            "`de Boer et al. (2026) "
            "<https://doi.org/10.64898/2026.02.17.706268>`__.",
            publications,
        ),
        "downloads": bars(
            f"Downloads ({sum(downloads.values()):,})",
            "Downloads from PyPI, excluding automated ones (software tests and "
            "servers that copy every package). They give an indication of the "
            "number of users. More statistics on `ClickPy "
            "<https://clickpy.clickhouse.com/dashboard/pcntoolkit>`__.",
            downloads,
        ),
    }
    text = PAGE.read_text(encoding="utf8")
    for name, section in sections.items():
        start, end = f".. {name}-start\n", f".. {name}-end\n"
        text = re.sub(
            f"{re.escape(start)}.*?{re.escape(end)}",
            lambda _, s=start, b=section, e=end: f"{s}\n{b}\n{e}",
            text,
            flags=re.DOTALL,
        )
    PAGE.write_text(text, encoding="utf8")
    print(f"Updated {PAGE}")


if __name__ == "__main__":
    main()
