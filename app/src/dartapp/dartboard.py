"""La diana: de un punto en mm a su sector, y la cuenta de 501. Funciones puras."""

import math
from collections.abc import Sequence

ORDER = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)  # desde arriba, como el reloj
START_SCORE = 501


def sector_at(x: float, y: float) -> str:
    """El sector de un punto en mm desde el centro (y hacia arriba), con los nombres de `scoring/`."""
    r = math.hypot(x, y)
    if r <= 6.35:
        return "50"
    if r <= 15.9:
        return "25"
    if r > 170:
        return "0"
    number = ORDER[int((math.degrees(math.atan2(x, y)) + 9) % 360 // 18)]
    ring = "T" if 99 <= r <= 107 else "D" if r >= 162 else "S"
    return f"{ring}{number}"


def points_of(sector: str) -> int:
    if sector.isdecimal():
        return int(sector)
    return int(sector[1:]) * {"S": 1, "D": 2, "T": 3}[sector[0]]


def turn_501(start: int, sectors: Sequence[str]) -> tuple[int, str | None]:
    """(lo que queda, "bust" | "checkout" | None). Se cierra con doble; al pasarse se vuelve a `start`."""
    left = start
    for sector in sectors:
        left -= points_of(sector)
        if left == 0 and (sector[0] == "D" or sector == "50"):
            return 0, "checkout"
        if left < 2:
            return start, "bust"
    return left, None
