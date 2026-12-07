"""Модуль інтеграції із зовнішнім API погоди."""

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def find_city(name: str):
    """Знайти координати міста за його назвою."""
    if not name or not name.strip():
        return None

    try:
        geo_params = {"name": name.strip(), "count": 1}
        geo_res = requests.get(GEOCODING_URL, params=geo_params, timeout=5)
        geo_res.raise_for_status()
        geo_data = geo_res.json()

        results = geo_data.get("results")
        if not results:
            return None

        location = results[0]
        return {
            "name": location.get("name", name),
            "latitude": location.get("latitude"),
            "longitude": location.get("longitude")
        }
    except requests.exceptions.RequestException:
        return None


def get_current_weather(city: str) -> dict:
    """Повернути поточну погоду в місті: температуру й швидкість вітру."""
    if not city or not city.strip():
        return {"error": "Введіть назву міста."}

    location = find_city(city)
    if not location:
        return {"error": f"Місто '{city}' не знайдено."}

    try:
        weather_params = {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current_weather": "true"
        }
        weather_res = requests.get(WEATHER_URL, params=weather_params, timeout=5)
        weather_res.raise_for_status()
        weather_data = weather_res.json()

        current = weather_data.get("current_weather")
        if not current:
            return {"error": "Не вдалося зчитати дані про погоду."}

        return {
            "city": location["name"],
            "temperature": current.get("temperature"),
            "windspeed": current.get("windspeed"),
        }

    except requests.exceptions.Timeout:
        return {"error": "Сервер Open-Meteo відповідає надто довго (таймаут)."}
    except requests.exceptions.HTTPError as e:
        return {"error": f"Помилка HTTP-сервера: {e.response.status_code}"}
    except requests.exceptions.RequestException:
        return {"error": "Мережева помилка при з'єднанні з сервісом погоди."}