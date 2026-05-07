#!/usr/bin/env python3
"""
Download NHS 111 Wales hospital search results, apply the A&E filter, and
extract the result-card addresses.

Requires:
    pip install requests beautifulsoup4
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup, Tag


START_URL = "https://111.wales.nhs.uk/localservices/?s=Hospital&pc=n&sort=default"
FILTER_FIELD = "ctl00$ContentPlaceHolder1$rblSearchFilters"
A_AND_E_EVENT_TARGET = "ctl00$ContentPlaceHolder1$rblSearchFilters$2"
A_AND_E_VALUE = "14"


@dataclass(frozen=True)
class Hospital:
    name: str
    address: list[str]
    phone: str
    url: str


def get_soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def form_action_url(soup: BeautifulSoup, page_url: str) -> str:
    form = soup.select_one("form#form1")
    if not form:
        raise RuntimeError("Could not find the ASP.NET form on the page.")
    action = form.get("action") or page_url
    return urljoin(page_url, action)


def build_postback_payload(soup: BeautifulSoup) -> dict[str, str]:
    form = soup.select_one("form#form1")
    if not form:
        raise RuntimeError("Could not find the ASP.NET form on the page.")

    payload: dict[str, str] = {}

    # Keep ASP.NET WebForms state fields such as __VIEWSTATE and
    # __EVENTVALIDATION. Hidden fields without a value still need a blank value.
    for field in form.select("input[type=hidden][name]"):
        name = field.get("name")
        if name:
            payload[name] = field.get("value", "")

    payload["__EVENTTARGET"] = A_AND_E_EVENT_TARGET
    payload["__EVENTARGUMENT"] = ""
    payload[FILTER_FIELD] = A_AND_E_VALUE

    return payload


def download_filtered_results(session: requests.Session) -> BeautifulSoup:
    response = session.get(START_URL, timeout=30)
    response.raise_for_status()
    initial_soup = get_soup(response.text)

    post_response = session.post(
        form_action_url(initial_soup, response.url),
        data=build_postback_payload(initial_soup),
        headers={"Referer": response.url},
        timeout=30,
    )
    post_response.raise_for_status()
    return get_soup(post_response.text)


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def paragraph_lines(paragraph: Tag) -> list[str]:
    nested_paragraphs = paragraph.find_all("p", recursive=False)
    if nested_paragraphs:
        return [
            text
            for nested in nested_paragraphs
            if (text := clean_text(nested.get_text(" ", strip=True)))
        ]

    text = clean_text(paragraph.get_text(" ", strip=True))
    return [text] if text else []


def looks_like_phone(value: str) -> bool:
    return sum(character.isdigit() for character in value) >= 7


def parse_card(card: Tag) -> Hospital | None:
    title_link = card.select_one("h4.card-title a")
    if not title_link:
        return None

    name = clean_text(title_link.get("title") or title_link.get_text(" ", strip=True))
    name = re.sub(r"^\d+\.\s*", "", name)
    detail_url = urljoin(START_URL, title_link.get("href", ""))

    # The site renders address lines as paragraph tags immediately after the
    # heading. The last following paragraph before the link block is the phone.
    text_lines: list[str] = []
    for sibling in title_link.find_parent("h4").find_next_siblings():
        if not isinstance(sibling, Tag):
            continue
        if "lslinks" in sibling.get("class", []):
            break
        if sibling.name == "p":
            text_lines.extend(paragraph_lines(sibling))

    phone = text_lines[-1] if text_lines and looks_like_phone(text_lines[-1]) else ""
    address = text_lines[:-1] if phone else text_lines

    return Hospital(name=name, address=address, phone=phone, url=detail_url)


def parse_hospitals(soup: BeautifulSoup) -> list[Hospital]:
    cards = soup.select(".nhsuk-card__content.ls-card")
    hospitals = [hospital for card in cards if (hospital := parse_card(card))]
    return hospitals


def write_csv(hospitals: Iterable[Hospital], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["name", "address", "phone", "url"],
        )
        writer.writeheader()
        for hospital in hospitals:
            writer.writerow(
                {
                    "name": hospital.name,
                    "address": ", ".join(hospital.address),
                    "phone": hospital.phone,
                    "url": hospital.url,
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract A&E hospital addresses from NHS 111 Wales."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/raw_data/nhs_wales_a_and_e_hospitals.csv"),
        help="CSV output path.",
    )
    args = parser.parse_args()

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (compatible; NHS111WalesAddressExtractor/1.0; "
                "+https://111.wales.nhs.uk/)"
            )
        }
    )

    hospitals = parse_hospitals(download_filtered_results(session))
    if not hospitals:
        raise RuntimeError("No hospital result cards were found after applying the A&E filter.")

    write_csv(hospitals, args.output)
    print(f"Wrote {len(hospitals)} hospitals to {args.output}")
    for hospital in hospitals:
        print(f"- {hospital.name}: {', '.join(hospital.address)}")


if __name__ == "__main__":
    main()
