"""Ranked title resolution over a web index, without catalog lyric access."""

import time

import httpx

from .matching import normalize
from .remote import RemoteError, cached, request

WIKI = "https://en.wikipedia.org/w/api.php"
UA = (
    "SingingResearchBot/1.0 (University of Minnesota CSCI 5511; https://cse.umn.edu/cs)"
)
# Fixed before querying. Resolve well-known alternate titles for CSD metadata.
ALIASES = {
    "en004": ["bingo was his name o", "bingo folk song"],
    "en007": ["oh my darling clementine"],
    "en016": ["grandfathers clock"],
    "en026": ["little robin redbreast"],
    "en028": ["london bridge"],
    "en041": ["incy wincy spider", "the itsy bitsy spider"],
    "en050": ["when you and i were young maggie"],
}


def resolve(hits, titles):
    """Keep engine order. Longest whole title wins within a hit."""
    ranked = []
    for hit in hits:
        text = " " + normalize(hit["title"]) + " "
        matches = [
            (-len(alias), song)
            for song, title in titles.items()
            for alias in [normalize(title), *ALIASES.get(song, [])]
            if " " + alias + " " in text
        ]
        if matches:
            song = min(matches)[1]
            if song not in ranked:
                ranked.append(song)
    return ranked


class Wikipedia:
    """Single-worker, title/URL only. Pause outside the retrieval timer."""

    def __init__(self):
        self.client = httpx.Client(headers={"User-Agent": UA}, timeout=15)
        self.last = 0

    def search(self, query, limit):
        params = dict(
            action="query",
            list="search",
            srsearch=query,
            format="json",
            srprop="",
            srlimit=limit,
        )

        def invoke():
            time.sleep(max(0, 1.1 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            raw, meta = request(self.client, "GET", WIKI, params=params, interval=1.1)
            try:
                hits = [
                    {
                        "title": item["title"],
                        "url": "https://en.wikipedia.org/?curid=" + str(item["pageid"]),
                    }
                    for item in raw["query"]["search"]
                ]
            except KeyError, TypeError:
                raise RemoteError("Malformed wiki response", meta) from None
            meta.update(estimated_usd=0.0)
            return hits, meta

        return cached([WIKI, params], invoke)
