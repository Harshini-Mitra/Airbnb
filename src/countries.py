"""Per-country settings for the pipeline and the web app.

Each country is one Inside Airbnb folder (data.insideairbnb.com/<path>/...). Prices stay in the
local currency: Inside Airbnb publishes them that way, and there is no single fixed rate to convert.

views:   hero zoom stops, [lon, lat, span in degrees of latitude, label, sub-label]
presets: example listings for the estimator (checked against the data at export time)
"""

COUNTRIES = {
    "australia": {
        "name": "Australia", "path": "australia", "currency": "AUD", "symbol": "$", "min_price": 30,
        "region_level": "file", "region_word": "regions",
        "views": [[134, -26.8, 34.5, "Australia", "11 regions"],
                  [151.13, -33.84, .42, "Sydney", "New South Wales"],
                  [151.255, -33.895, .07, "Bondi", "Eastern beaches, Sydney"]],
        "focus_region": "Sydney",
        "presets": [
            ["Bondi 2-bed apartment", "Sydney", "Waverley", "Entire home/apt", "Apartment / unit", 4, 2, 2, 1, 0, ["wifi", "kitchen", "washer"]],
            ["Hobart cottage", "Tasmania", "Hobart", "Entire home/apt", "Cottage / cabin", 2, 1, 1, 1, 0, ["wifi", "kitchen", "fireplace", "free_parking"]],
            ["Margaret River family house", "Western Australia", "AUGUSTA-MARGARET RIVER", "Entire home/apt", "House", 8, 4, 5, 2, 0, ["wifi", "kitchen", "washer", "bbq", "air_con", "free_parking"]],
            ["Noosa beach house", "Sunshine Coast", "Noosa Heads", "Entire home/apt", "House", 6, 3, 3, 2, 0, ["wifi", "kitchen", "washer", "pool", "air_con", "beach_access"]],
            ["Melbourne CBD room", "Melbourne", "Melbourne", "Private room", "Apartment / unit", 2, 1, 1, 1, 1, ["wifi", "kitchen", "washer"]],
        ],
    },
    "new-zealand": {
        "name": "New Zealand", "path": "new-zealand", "currency": "NZD", "symbol": "NZ$", "min_price": 30,
        "region_level": "region_parent_name", "region_word": "districts",  # NZ files use district/ward columns
        "views": [[172.8, -41.2, 14, "New Zealand", "Aotearoa"],
                  [174.78, -36.87, .55, "Auckland", "North Island"],
                  [168.68, -45.03, .3, "Queenstown", "Otago"]],
        "focus_region": "Auckland",
        "presets": [],
    },
    "japan": {
        "name": "Japan", "path": "japan", "currency": "JPY", "symbol": "¥", "min_price": 2500,
        "region_level": "file",
        "views": [[139.6, 35.69, .75, "Tokyo", "Tokyo Metropolis"],
                  [139.73, 35.69, .2, "Central Tokyo", "Inside the Yamanote line"],
                  [139.70, 35.695, .05, "Shinjuku", "West Tokyo"]],
        "focus_region": "Tokyo",
        "presets": [],
    },
    "united-kingdom": {
        "name": "United Kingdom", "path": "united-kingdom", "currency": "GBP", "symbol": "£", "min_price": 15,
        "region_level": "file",
        "views": [[-2.6, 53.9, 9.5, "United Kingdom", "4 cities"],
                  [-0.12, 51.505, .5, "London", "England"],
                  [-0.135, 51.512, .06, "Soho", "West End, London"]],
        "focus_region": "London",
        "presets": [],
    },
    "canada": {
        "name": "Canada", "path": "canada", "currency": "CAD", "symbol": "C$", "min_price": 30,
        "region_level": "file",
        "views": [[-96, 50.5, 21, "Canada", "8 cities"],
                  [-79.40, 43.70, .45, "Toronto", "Ontario"],
                  [-79.385, 43.650, .06, "Downtown Toronto", "Ontario"]],
        "focus_region": "Toronto",
        "presets": [],
    },
    "united-states": {
        "name": "United States", "path": "united-states", "currency": "USD", "symbol": "US$", "min_price": 20,
        "region_level": "file",
        "views": [[-97, 38.5, 27, "United States", "35 cities"],
                  [-118.33, 34.03, .6, "Los Angeles", "California"],
                  [-118.475, 34.005, .07, "Santa Monica and Venice", "Los Angeles"]],
        "focus_region": "Los Angeles",
        "presets": [],
    },
}

# Nicer names for Inside Airbnb folder names
REGION_NAMES = {
    "clark-county-nv": "Las Vegas (Clark County)", "twin-cities-msa": "Twin Cities", "salem-or": "Salem",
    "washington-dc": "Washington, D.C.", "new-york-city": "New York City", "broward-county": "Broward County",
    "san-mateo-county": "San Mateo County", "santa-clara-county": "Santa Clara County",
    "santa-cruz-county": "Santa Cruz County", "quebec-city": "Quebec City", "greater-manchester": "Greater Manchester",
    "rhode-island": "Rhode Island",
}
