import math
import httpx
from typing import List, Dict, Any


def get_distance_from_lat_lon_in_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float
) -> float:

    R = 6371

    dLat = math.radians(lat2 - lat1)
    dLon = math.radians(lon2 - lon1)

    a = (
        math.sin(dLat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dLon / 2) ** 2
    )

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return round(R * c, 2)


async def geocode_location(location: str):

    url = "https://nominatim.openstreetmap.org/search"

    params = {
        "q": location,
        "format": "json",
        "limit": 1
    }

    async with httpx.AsyncClient(timeout=60) as client:

        response = await client.get(
            url,
            params=params,
            headers={
                "User-Agent": "MarketAnalystApp/1.0"
            }
        )

        response.raise_for_status()

        data = response.json()

        if not data:
            raise ValueError(f"Location not found: {location}")

        return (
            float(data[0]["lat"]),
            float(data[0]["lon"])
        )


async def fetch_nearby_amenities(
    lat: float,
    lon: float,
    radius: int = 5000
) -> List[Dict[str, Any]]:

    query = f"""
    [out:json][timeout:120];
    (
      node["amenity"](around:{radius},{lat},{lon});
      way["amenity"](around:{radius},{lat},{lon});
      relation["amenity"](around:{radius},{lat},{lon});

      node["shop"](around:{radius},{lat},{lon});
      way["shop"](around:{radius},{lat},{lon});

      node["office"](around:{radius},{lat},{lon});
      way["office"](around:{radius},{lat},{lon});

      node["railway"](around:{radius},{lat},{lon});
      way["railway"](around:{radius},{lat},{lon});
      
      node["station"~"subway"](around:{radius},{lat},{lon});
      way["station"~"subway"](around:{radius},{lat},{lon});

      node["public_transport"](around:{radius},{lat},{lon});
      way["public_transport"](around:{radius},{lat},{lon});
    );
    out center tags;
    """

    overpass_urls = [
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass-api.de/api/interpreter"
    ]

    async with httpx.AsyncClient(timeout=180) as client:

        data = None

        for url in overpass_urls:

            try:

                response = await client.post(
                    url,
                    content=query,
                    headers={
                        "User-Agent": "MarketAnalystApp/1.0"
                    }
                )

                print("STATUS:", response.status_code)

                if response.status_code == 200:
                    data = response.json()
                    break

                print(response.text[:1000])

            except Exception as e:
                print("Overpass Error:", e)

        if data is None:
            raise ValueError(
                "Unable to fetch OSM amenities"
            )

        amenities = []

        for element in data.get("elements", []):

            tags = element.get("tags", {})

            name = tags.get("name")

            if not name:
                continue

            if element["type"] == "node":

                e_lat = element.get("lat")
                e_lon = element.get("lon")

            else:

                center = element.get("center", {})

                e_lat = center.get("lat")
                e_lon = center.get("lon")

            if e_lat is None or e_lon is None:
                continue

            category = (
                tags.get("amenity")
                or tags.get("shop")
                or tags.get("office")
                or tags.get("railway")
                or tags.get("public_transport")
                or "other"
            )

            distance = get_distance_from_lat_lon_in_km(
                lat,
                lon,
                e_lat,
                e_lon
            )

            amenities.append({
                "name": name,
                "type": category,
                "distance": distance
            })

        amenities.sort(
            key=lambda x: x["distance"]
        )

        return amenities[:150]