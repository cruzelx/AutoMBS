"""Download MBS schedule XML from health.gov.au."""

import logging
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

MBS_XML_URL = (
    "https://www.mbsonline.gov.au/internet/mbsonline/publishing.nsf/"
    "650f3eec0dfb990fca25692100069854/dd6984c45a944962ca258d8600139d55/"
    "$FILE/MBS-XML-20260301-version%202.XML"
)
DEFAULT_OUTPUT = Path("data/mbs_schedule.xml")


def download(output: Path = DEFAULT_OUTPUT) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading MBS schedule from %s", MBS_XML_URL)
    with httpx.stream("GET", MBS_XML_URL, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with output.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=65536):
                f.write(chunk)

    size_mb = output.stat().st_size / 1_048_576
    logger.info("Saved %.1f MB to %s", size_mb, output)
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download()
