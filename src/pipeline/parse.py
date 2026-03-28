"""
Parse MBS schedule XML into structured item dicts.

MBS items are organised in three levels: Category → Group → SubGroup.
Category is a broad division (e.g. "1" = Professional Attendances, "6" = Pathology).
Group is a finer subdivision within a category (e.g. "A1", "A3") and is the most
reliable signal for which provider type performs the service.
The XML ProviderType field encodes the provider directly (e.g. "G"=GP, "S"=specialist)
but is only populated for dental, pathology, and a handful of other items — it is NULL
for most Category 1 GP/specialist attendances. For those items, provider_category is
derived from the Group prefix instead. Category is used as a last-resort fallback for
diagnostic, procedural, pathology, and imaging items where neither field is set.
"""

import json
import logging
from pathlib import Path

from lxml import etree

logger = logging.getLogger(__name__)

DEFAULT_INPUT = Path("data/mbs_schedule.xml")
DEFAULT_OUTPUT = Path("data/mbs_items.json")

# Group prefix → provider category (Category 1 attendances)
_GROUP_PROVIDER: dict[str, str] = {
    "A1": "GP",
    "A2": "non-specialist",
    "A3": "specialist",
    "A4": "consultant-physician",
    "A5": "prolonged-attendance",
    "A6": "group-therapy",
    "A7": "non-specialist",  # acupuncture / prescribed medical practitioner
}

# ProviderType XML code → readable label (populated for dental/pathology/etc.)
_PROVIDER_TYPE_LABEL: dict[str, str] = {
    "AD": "dental",
    "AO": "orthodontist",
    "AOS": "oral-surgeon",
    "C": "computerised-facility",
    "G": "GP",
    "HR": "hospital",
    "NC": "non-computerised-facility",
    "OP": "pathologist",
    "S": "specialist",
    "SP": "specialist-pathologist",
}

# Category → provider category fallback when group gives no match
_CATEGORY_PROVIDER: dict[str, str] = {
    "2": "diagnostic",
    "3": "procedural",
    "6": "pathology",
    "8": "imaging",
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


def _derive_provider(category: str, group: str, provider_type_code: str) -> str:
    """Return a normalised provider category string."""
    if provider_type_code:
        return _PROVIDER_TYPE_LABEL.get(provider_type_code, provider_type_code)
    group_prefix = group[:2] if len(group) >= 2 else group
    if group_prefix in _GROUP_PROVIDER:
        return _GROUP_PROVIDER[group_prefix]
    return _CATEGORY_PROVIDER.get(category, "")


def _extract_item(el: etree._Element) -> dict | None:
    item_num = _text(el, "ItemNum")
    descriptor = _text(el, "Description")
    if not item_num or not descriptor:
        return None

    # Skip items that have ended
    if _text(el, "ItemEndDate"):
        return None

    try:
        item_number = int(item_num)
    except ValueError:
        logger.warning("Skipping item with non-integer ItemNum: %r", item_num)
        return None

    # BenefitType determines which benefit fields are populated:
    # A=75% only, B=85% only, C=75%+85%, D=75%+100%, E=100% only
    benefit_type = _text(el, "BenefitType") or ""
    category = _text(el, "Category") or ""
    group = _text(el, "Group") or ""
    provider_type_code = _text(el, "ProviderType") or ""

    return {
        "item_number": item_number,
        "descriptor": descriptor.strip(),
        "category": category,
        "group": group,
        "subgroup": _text(el, "SubGroup") or "",
        "provider_category": _derive_provider(category, group, provider_type_code),
        "item_type": _text(el, "ItemType") or "",     # S=standard, P=precedent, D=3C
        "fee_type": _text(el, "FeeType") or "",        # N=normal, D=derived
        "benefit_type": benefit_type,                  # A=75%, B=85%, C=75+85%, D=75+100%, E=100%
        "schedule_fee": _float(el, "ScheduleFee"),
        "benefit_75": _float(el, "Benefit75"),
        "benefit_85": _float(el, "Benefit85"),
        "benefit_100": _float(el, "Benefit100"),
        "attracts_anaesthetic": _text(el, "Anaes") == "Y",
    }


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
