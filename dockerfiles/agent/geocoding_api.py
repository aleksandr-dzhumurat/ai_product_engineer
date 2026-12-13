import os
import time
from urllib.parse import quote

import requests

LEMESOS_CENTRE = (34.707130, 33.022617)

# Google Text Search понимает "restaurants" как тип места. Геокодер Geoapify ищет по названию
# и адресу, поэтому запросы-категории идут в Places API. Ключи пишутся в нижнем регистре.
# Полный список категорий: https://apidocs.geoapify.com/docs/places/
CATEGORY_QUERIES = {
    'restaurant': 'catering.restaurant', 'restaurants': 'catering.restaurant',
    'cafe': 'catering.cafe', 'cafes': 'catering.cafe', 'coffee': 'catering.cafe',
    'bar': 'catering.bar,catering.pub', 'bars': 'catering.bar,catering.pub',
    'tourist attraction': 'tourism.attraction,tourism.sights',
    'tourist attractions': 'tourism.attraction,tourism.sights',
    'attractions': 'tourism.attraction,tourism.sights',
    'museum': 'entertainment.museum', 'museums': 'entertainment.museum',
    'hotel': 'accommodation.hotel', 'hotels': 'accommodation.hotel',
    'park': 'leisure.park', 'parks': 'leisure.park',
    'beach': 'beach', 'beaches': 'beach',
    'pharmacy': 'healthcare.pharmacy', 'pharmacies': 'healthcare.pharmacy',
    'hospital': 'healthcare.hospital', 'hospitals': 'healthcare.hospital',
    'supermarket': 'commercial.supermarket', 'supermarkets': 'commercial.supermarket',
    'shopping mall': 'commercial.shopping_mall', 'shopping malls': 'commercial.shopping_mall',
    'bank': 'service.financial.bank', 'banks': 'service.financial.bank',
    'atm': 'service.financial.atm', 'atms': 'service.financial.atm',
    'gas station': 'service.vehicle.fuel', 'gas stations': 'service.vehicle.fuel',
    'parking': 'parking',
}

# Geoapify не нашёл сам объект и вернул город, район или страну из запроса.
# Опечатка "disrict" есть в самом API; правильное написание оставлено на случай исправления.
NOT_FOUND_MATCHES = {'match_by_city_or_disrict', 'match_by_city_or_district', 'match_by_country_or_state'}

RETRY_STATUSES = {408, 429, 500, 502, 503, 504}


class GeoapifyPlaceApi:
    """Замена GooglePlaceApi: те же методы, аргументы и формат ответов, но данные Geoapify/OSM."""

    def __init__(self):
        self.url = 'https://api.geoapify.com'
        self.api_key = os.getenv('GEOAPIFY_TOKEN', '').strip()
        if not self.api_key:
            raise ValueError("GEOAPIFY_TOKEN environment variable is required")
        self.lang = 'en'
        # Необязательный кэш с методами get(params) и put(params, body), например ResponseCache.
        # Ключ API в него не попадает.
        self.cache = None

    def shareble_link(self, lat, lng):
        """Ссылка на точку в Google Maps. Запроса к API нет, поэтому она бесплатна."""
        location_param = quote(f'{lat},{lng}')
        return f"https://www.google.com/maps?q={location_param}"

    def shareble_link_pretty(self, place_id):
        """ATTENTION: дополнительный платный запрос. Если координаты уже есть, берите shareble_link.

        Нужен place_id от Geoapify: идентификаторы Google здесь не работают.
        """
        features = self._get('/v2/place-details', {'id': place_id, 'features': 'details', 'lang': self.lang})
        for feature in features:
            props = feature.get('properties') or {}
            lat, lng = props.get('lat'), props.get('lon')
            geometry = feature.get('geometry') or {}
            if (lat is None or lng is None) and geometry.get('type') == 'Point':
                lng, lat = geometry['coordinates'][:2]
            if lat is not None and lng is not None:
                return self.shareble_link(lat, lng)
        raise RuntimeError("Place details request failed: no coordinates for this place_id")

    def api_request(self, q: str, lat_lng: str | None):
        if lat_lng is None:
            lat, lng = LEMESOS_CENTRE
        else:
            lat, lng = (float(value) for value in lat_lng.split(','))
        radius = 5000
        # В Geoapify долгота идёт первой, в Google первой идёт широта.
        params = {'bias': f'proximity:{lng},{lat}', 'limit': 20, 'lang': self.lang}

        categories = CATEGORY_QUERIES.get(' '.join(q.lower().split()))
        if categories:
            params.update({'categories': categories, 'conditions': 'named',
                           'filter': f'circle:{lng},{lat},{radius}'})
            features = self._get('/v2/places', params)
        else:
            # Как и в Google Text Search, точка здесь только подсказка, а не жёсткая граница.
            params.update({'text': q, 'format': 'geojson'})
            features = [f for f in self._get('/v1/geocode/search', params) if self._is_found(f)]
        return [self._to_google_format(f) for f in features]

    def find_place(self, place_name: str):
        """place_name Serbia, Belgrade"""
        # Без countrycode:none Geoapify сначала ищет в стране, определённой по IP сервера.
        params = {'text': place_name, 'format': 'geojson', 'bias': 'countrycode:none',
                  'limit': 1, 'lang': self.lang}
        for feature in self._get('/v1/geocode/search', params):
            if self._is_found(feature):
                props = feature['properties']
                return f"{props['lat']},{props['lon']}"
        raise RuntimeError("Geocoding failed: ZERO_RESULTS (status: ZERO_RESULTS)")

    @staticmethod
    def _is_found(feature):
        # Порога по confidence нет намеренно: у верного объекта, найденного по одному
        # названию, Geoapify ставит confidence 0 даже при full_match.
        rank = feature['properties'].get('rank') or {}
        return rank.get('match_type') not in NOT_FOUND_MATCHES

    @staticmethod
    def _to_google_format(feature):
        props = feature['properties']
        categories = props.get('categories') or [props.get('category') or props.get('result_type')]
        return {
            'name': props.get('name') or props.get('address_line1') or props.get('formatted', ''),
            'formatted_address': props.get('formatted', ''),
            'place_id': props.get('place_id'),
            'geometry': {'location': {'lat': props['lat'], 'lng': props['lon']}},
            'types': [c for c in categories if c],
        }

    def _get(self, path, params):
        """GET с повторами. Возвращает features, при любой ошибке бросает RuntimeError без ключа API."""
        cache_params = dict(params, endpoint=path)
        if self.cache is not None and (cached := self.cache.get(cache_params)) is not None:
            return cached['features']

        for attempt in range(3):
            if attempt:
                time.sleep(attempt)
            try:
                response = requests.get(self.url + path, params=dict(params, apiKey=self.api_key), timeout=30)
            except requests.RequestException as exc:
                # В тексте исключения requests есть URL вместе с ключом, поэтому берём только тип.
                error, status = type(exc).__name__, 'NETWORK_ERROR'
                continue
            try:
                data = response.json()
            except ValueError:
                data = None
            if response.status_code == 200:
                if not isinstance(data, dict) or not isinstance(data.get('features'), list):
                    error, status = 'unexpected response body', 200
                    break
                if self.cache is not None:
                    self.cache.put(cache_params, data)
                return data['features']
            message = data.get('message') if isinstance(data, dict) else None
            error, status = str(message or 'Unknown error').replace(self.api_key, '***'), response.status_code
            if status not in RETRY_STATUSES:
                break
        raise RuntimeError(f"Geoapify request failed: {error} (status: {status})") from None


# Старое имя, чтобы существующие импорты продолжали работать.
GooglePlaceApi = GeoapifyPlaceApi


def main():
    """Test the GeoapifyPlaceApi functionality"""
    try:
        api = GeoapifyPlaceApi()
        print("Testing GeoapifyPlaceApi...")

        # Test 1: Find coordinates for a city
        print("\n1. Testing find_place() - Geocoding")
        place = "Paris, France"
        coords = api.find_place(place)
        print(f"Coordinates for {place}: {coords}")

        # Test 2: Generate shareable link
        print("\n2. Testing shareble_link()")
        lat, lng = coords.split(',')
        share_link = api.shareble_link(lat, lng)
        print(f"Shareable link: {share_link}")

        # Tests 3-5: two category searches and one search by name
        for number, query in enumerate(("restaurants", "tourist attractions", "Louvre Museum"), 3):
            print(f"\n{number}. Testing api_request() - {query}")
            places = api.api_request(query, coords)
            print(f"Found {len(places)} results near {place}:")
            for i, found in enumerate(places[:3], 1):
                print(f"  {i}. {found.get('name', 'N/A')} - {found.get('formatted_address', 'N/A')}")

    except Exception as e:
        print(f"Error during testing: {e}")
        print("Make sure GEOAPIFY_TOKEN is set in your environment")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    main()
