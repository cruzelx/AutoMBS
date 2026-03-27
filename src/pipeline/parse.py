"""Parse MBS schedule XML into structured item dicts."""

import json
import logging
from pathlib import Path

from lxml import etree

logger = logging.getLogger(__name__)

DEFAULT_INPUT = Path("data/mbs_schedule.xml")
DEFAULT_OUTPUT = Path("data/mbs_items.json")


def parse(input_path: Path = DEFAULT_INPUT) -> list[dict]:
    logger.info("Parsing %s", input_path)
    tree = etree.parse(input_path)
    root = tree.getroot()

    items = []
    for item_el in root.iter("Data"):
        item = _extract_item(item_el)
        if item:
            items.append(item)

    logger.info("Parsed %d MBS items", len(items))
    return items


def _extract_item(el: etree._Element) -> dict | None:
    item_num = _text(el, "ItemNum")
    descriptor = _text(el, "Description")
    if not item_num or not descriptor:
        return None

    # Skip items that have ended
    if _text(el, "ItemEndDate"):
        return None

    return {
        "item_number": int(item_num),
        "descriptor": descriptor.strip(),
        "category": _text(el, "Category") or "",
        "group": _text(el, "Group") or "",
        "subgroup": _text(el, "SubGroup") or "",
        "provider_type": _text(el, "ProviderType") or "",
        "item_type": _text(el, "ItemType") or "",
        "schedule_fee": _float(el, "ScheduleFee"),
        "benefit_100": _float(el, "Benefit100"),
    }


def _text(el: etree._Element, tag: str) -> str | None:
    child = el.find(tag)
    return child.text.strip() if child is not None and child.text else None


def _float(el: etree._Element, tag: str) -> float | None:
    val = _text(el, tag)
    try:
        return float(val) if val else None
    except ValueError:
        return None


def save(items: list[dict], output: Path = DEFAULT_OUTPUT) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(items, indent=2))
    logger.info("Saved %d items to %s", len(items), output)
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    items = parse()
    save(items)
    print(f"Sample item:\n{json.dumps(items[0], indent=2)}")
