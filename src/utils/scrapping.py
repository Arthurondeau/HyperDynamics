import requests
from bs4 import BeautifulSoup
import urllib3
import re
import csv
import pandas as pd


def remove_urls(text):
    """Remove any http/https URLs from a string, including URL suffixes after ' - http' or ' - www'."""
    # First handle the specific case of URL suffixes after " - http" or " - www"
    if ' - http' in text:
        text = text.split(' - http')[0]
    elif ' - www' in text:
        text = text.split(' - www')[0]
    
    # Then remove any remaining standalone URLs
    text = re.sub(r'http[s]?://\S+', '', text)
    
    # Clean up any trailing dashes and whitespace
    return text.rstrip(' -').strip()


def mapping_variations():
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    url_from = "https://wikileaks.org/plusd/about-fr/"
    url_to = "https://wikileaks.org/plusd/about-to/"

    # Initialize mappings
    variation_to_country_from = {}
    variation_to_city_from = {}
    variation_to_country_to = {}
    variation_to_city_to = {}

    variation_to_organisation = {}
    variation_to_us_office = {}
    variation_to_individual = {}

    all_countries_from = set()
    all_cities_from = set()
    all_countries_to = set()
    all_cities_to = set()

    all_organisations_from = set()
    all_organisations_to = set()
    all_us_offices_from = set()
    all_us_offices_to = set()
    all_individuals_from = set()
    all_individuals_to = set()

    # acr1: Country, City, Variations
    def extract_acr1(url, country_dict, city_dict, countries_set, cities_set):
        print(f"Processing acr1 from {url}")
        try:
            response = requests.get(url, verify=False)
            response.raise_for_status()
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.select_one('#content #acr1')
        if not table:
            print(f"Table #acr1 not found in {url}")
            return

        rows = table.select('tbody tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) != 3:
                continue
            country = remove_urls(cols[0].get_text(strip=True))
            city = remove_urls(cols[1].get_text(strip=True))
            #Handle Exceptions

            if 'MERCOSUR' in city:
                city = 'Southern Common Market (MERCOSUR-Mercado Común del Sur)'

            variation_cell = cols[2].get_text(strip=True)
            variations = [v.strip() for v in variation_cell.split('|') if v.strip()]
            for var in variations:
                country_dict[var] = country
                city_dict[var] = city
                countries_set.add(country)
                cities_set.add(city)

    # acr2/3/4: Label, Variations, [Reference]
    def extract_table_variations(url, table_id, label_index, var_index, mapping_dict, label_set):
        print(f"Processing {table_id} from {url}")
        try:
            response = requests.get(url, verify=False)
            response.raise_for_status()
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.select_one(f'#content #{table_id}')
        if not table:
            print(f"Table #{table_id} not found in {url}")
            return

        rows = table.select('tbody tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) <= max(label_index, var_index):
                continue
            label = remove_urls(cols[label_index].get_text(strip=True))
            variations = [v.strip() for v in cols[var_index].get_text(strip=True).split('|') if v.strip()]
            for var in variations:
                mapping_dict[var] = label
                label_set.add(label)

    # Process acr1
    extract_acr1(url_from, variation_to_country_from, variation_to_city_from, all_countries_from, all_cities_from)
    extract_acr1(url_to, variation_to_country_to, variation_to_city_to, all_countries_to, all_cities_to)

    # Process acr2 (US Offices)
    extract_table_variations(url_from, 'acr2', 0, 1, variation_to_us_office, all_us_offices_from)
    extract_table_variations(url_to, 'acr2', 0, 1, variation_to_us_office, all_us_offices_to)

    # Process acr3 (Organisations)
    extract_table_variations(url_from, 'acr3', 0, 1, variation_to_organisation, all_organisations_from)
    extract_table_variations(url_to, 'acr3', 0, 1, variation_to_organisation, all_organisations_to)

    # Process acr4 (Individuals)
    extract_table_variations(url_from, 'acr4', 0, 1, variation_to_individual, all_individuals_from)
    extract_table_variations(url_to, 'acr4', 0, 1, variation_to_individual, all_individuals_to)

    # Sample outputs
    print("\nSample: Variation to Country (from)")
    for k, v in list(variation_to_country_from.items())[:5]:
        print(f"{k}: {v}")

    print("\nSample: Variation to Organisation")
    for k, v in list(variation_to_organisation.items())[:5]:
        print(f"{k}: {v}")

    print("\nSample: Variation to US Office")
    for k, v in list(variation_to_us_office.items())[:5]:
        print(f"{k}: {v}")

    print("\nSample: Variation to Individual")
    for k, v in list(variation_to_individual.items())[:5]:
        print(f"{k}: {v}")

    # Print sizes of all sets
    print("\nSizes of sets:")
    print(f"Countries (from): {len(all_countries_from)}")
    print(f"Cities (from): {len(all_cities_from)}")
    print(f"Countries (to): {len(all_countries_to)}")
    print(f"Cities (to): {len(all_cities_to)}")
    print(f"Organisations (from): {len(all_organisations_from)}")
    print(f"Organisations (to): {len(all_organisations_to)}")
    print(f"US Offices (from): {len(all_us_offices_from)}")
    print(f"US Offices (to): {len(all_us_offices_to)}")
    print(f"Individuals (from): {len(all_individuals_from)}")
    print(f"Individuals (to): {len(all_individuals_to)}")


    return {
        'country_from': variation_to_country_from,
        'city_from': variation_to_city_from,
        'country_to': variation_to_country_to,
        'city_to': variation_to_city_to,
        'us_office_map': variation_to_us_office,
        'organisation_map': variation_to_organisation,
        'individual_map': variation_to_individual,
        'countries_from': all_countries_from,
        'cities_from': all_cities_from,
        'countries_to': all_countries_to,
        'cities_to': all_cities_to,
        'organisations_from': all_organisations_from,
        'organisations_to': all_organisations_to,
        'us_offices_from': all_us_offices_from,
        'us_offices_to': all_us_offices_to,
        'individuals_from': all_individuals_from,
        'individuals_to': all_individuals_to
    }


def mapping_variations_2_csv():
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    url_from = "https://wikileaks.org/plusd/about-fr/"
    url_to = "https://wikileaks.org/plusd/about-to/"

    # Initialize mappings
    variation_to_country_from = {}
    variation_to_city_from = {}
    variation_to_country_to = {}
    variation_to_city_to = {}

    variation_to_organisation = {}
    variation_to_us_office = {}
    variation_to_individual = {}

    all_countries_from = set()
    all_cities_from = set()
    all_countries_to = set()
    all_cities_to = set()

    all_organisations_from = set()
    all_organisations_to = set()
    all_us_offices_from = set()
    all_us_offices_to = set()
    all_individuals_from = set()
    all_individuals_to = set()

    data_acr1 = []
    data_acr2 = []

    # acr1: Country, City, Variations
    def extract_acr1(url, country_dict, city_dict, countries_set, cities_set):
        print(f"Processing acr1 from {url}")
        try:
            response = requests.get(url, verify=False)
            response.raise_for_status()
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.select_one('#content #acr1')
        if not table:
            print(f"Table #acr1 not found in {url}")
            return

        rows = table.select('tbody tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) != 3:
                continue
            country = remove_urls(cols[0].get_text(strip=True))
            city = remove_urls(cols[1].get_text(strip=True))

            variation_cell = cols[2].get_text(strip=True)
            variations = [v.strip() for v in variation_cell.split('|') if v.strip()]
            data_acr1.append([country, city, variations])
            for var in variations:
                country_dict[var] = country
                city_dict[var] = city
                countries_set.add(country)
                cities_set.add(city)
        # Save to CSV
        df = pd.DataFrame(data_acr1, columns=["country", "city", "variations"])
        df.to_csv("/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/datasets/US_Cables/data_acr1_mapping.csv", index=False)\
        

    
    # acr2/3/4: Label, Variations, [Reference]
    def extract_table_variations(url, table_id, label_index, var_index, mapping_dict, label_set):
        print(f"Processing {table_id} from {url}")
        try:
            response = requests.get(url, verify=False)
            response.raise_for_status()
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.select_one(f'#content #{table_id}')
        if not table:
            print(f"Table #{table_id} not found in {url}")
            return

        rows = table.select('tbody tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) <= max(label_index, var_index):
                continue
            label = remove_urls(cols[label_index].get_text(strip=True))
            variations = [v.strip() for v in cols[var_index].get_text(strip=True).split('|') if v.strip()]
            data_acr2.append([label, label, variations])
            for var in variations:
                mapping_dict[var] = label
                label_set.add(label)
        # Save to CSV
        df = pd.DataFrame(data_acr2, columns=["country", "city", "variations"])
        df.to_csv("/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/datasets/US_Cables/data_acr2_mapping.csv", index=False)

    # Process acr1
    extract_acr1(url_from, variation_to_country_from, variation_to_city_from, all_countries_from, all_cities_from)
    extract_acr1(url_to, variation_to_country_to, variation_to_city_to, all_countries_to, all_cities_to)

    # Process acr2 (US Offices)
    extract_table_variations(url_from, 'acr2', 0, 1, variation_to_us_office, all_us_offices_from)
    extract_table_variations(url_to, 'acr2', 0, 1, variation_to_us_office, all_us_offices_to)



def mapping_variations_clean():
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    url_from = "https://wikileaks.org/plusd/about-fr/"
    url_to = "https://wikileaks.org/plusd/about-to/"

    # Initialize mappings
    variation_to_country_from = {}
    variation_to_city_from = {}
    variation_to_country_to = {}
    variation_to_city_to = {}

    variation_to_organisation = {}
    variation_to_us_office = {}
    variation_to_individual = {}

    all_countries_from = set()
    all_cities_from = set()
    all_countries_to = set()
    all_cities_to = set()

    all_organisations_from = set()
    all_organisations_to = set()
    all_us_offices_from = set()
    all_us_offices_to = set()
    all_individuals_from = set()
    all_individuals_to = set()

    # acr1: Country, City, Variations
    def extract_acr1(url, country_dict, city_dict, countries_set, cities_set):
        print(f"Processing acr1 from {url}")
        try:
            response = requests.get(url, verify=False)
            response.raise_for_status()
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.select_one('#content #acr1')
        if not table:
            print(f"Table #acr1 not found in {url}")
            return

        rows = table.select('tbody tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) != 3:
                continue
            country = remove_urls(cols[0].get_text(strip=True))
            city = remove_urls(cols[1].get_text(strip=True))
            #Handle Exceptions

            if 'MERCOSUR' in city:
                city = 'Southern Common Market (MERCOSUR-Mercado Común del Sur)'

            variation_cell = cols[2].get_text(strip=True)
            variations = [v.strip() for v in variation_cell.split('|') if v.strip()]
            for var in variations:
                country_dict[var] = country
                city_dict[var] = city
                countries_set.add(country)
                cities_set.add(city)

    # acr2/3/4: Label, Variations, [Reference]
    def extract_table_variations(url, table_id, label_index, var_index, mapping_dict, label_set):
        print(f"Processing {table_id} from {url}")
        try:
            response = requests.get(url, verify=False)
            response.raise_for_status()
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
            return

        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.select_one(f'#content #{table_id}')
        if not table:
            print(f"Table #{table_id} not found in {url}")
            return

        rows = table.select('tbody tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) <= max(label_index, var_index):
                continue
            label = remove_urls(cols[label_index].get_text(strip=True))
            variations = [v.strip() for v in cols[var_index].get_text(strip=True).split('|') if v.strip()]
            for var in variations:
                mapping_dict[var] = label
                label_set.add(label)

    # Process acr1
    extract_acr1(url_from, variation_to_country_from, variation_to_city_from, all_countries_from, all_cities_from)
    extract_acr1(url_to, variation_to_country_to, variation_to_city_to, all_countries_to, all_cities_to)

    # Process acr2 (US Offices)
    extract_table_variations(url_from, 'acr2', 0, 1, variation_to_us_office, all_us_offices_from)
    extract_table_variations(url_to, 'acr2', 0, 1, variation_to_us_office, all_us_offices_to)

    # Process acr3 (Organisations)
    extract_table_variations(url_from, 'acr3', 0, 1, variation_to_organisation, all_organisations_from)
    extract_table_variations(url_to, 'acr3', 0, 1, variation_to_organisation, all_organisations_to)

    # Process acr4 (Individuals)
    extract_table_variations(url_from, 'acr4', 0, 1, variation_to_individual, all_individuals_from)
    extract_table_variations(url_to, 'acr4', 0, 1, variation_to_individual, all_individuals_to)

    # Sample outputs
    print("\nSample: Variation to Country (from)")
    for k, v in list(variation_to_country_from.items())[:5]:
        print(f"{k}: {v}")

    print("\nSample: Variation to Organisation")
    for k, v in list(variation_to_organisation.items())[:5]:
        print(f"{k}: {v}")

    print("\nSample: Variation to US Office")
    for k, v in list(variation_to_us_office.items())[:5]:
        print(f"{k}: {v}")

    print("\nSample: Variation to Individual")
    for k, v in list(variation_to_individual.items())[:5]:
        print(f"{k}: {v}")

    # Print sizes of all sets
    print("\nSizes of sets:")
    print(f"Countries (from): {len(all_countries_from)}")
    print(f"Cities (from): {len(all_cities_from)}")
    print(f"Countries (to): {len(all_countries_to)}")
    print(f"Cities (to): {len(all_cities_to)}")
    print(f"Organisations (from): {len(all_organisations_from)}")
    print(f"Organisations (to): {len(all_organisations_to)}")
    print(f"US Offices (from): {len(all_us_offices_from)}")
    print(f"US Offices (to): {len(all_us_offices_to)}")
    print(f"Individuals (from): {len(all_individuals_from)}")
    print(f"Individuals (to): {len(all_individuals_to)}")


    return {
        'country_from': variation_to_country_from,
        'city_from': variation_to_city_from,
        'country_to': variation_to_country_to,
        'city_to': variation_to_city_to,
        'us_office_map': variation_to_us_office,
        'organisation_map': variation_to_organisation,
        'individual_map': variation_to_individual,
        'countries_from': all_countries_from,
        'cities_from': all_cities_from,
        'countries_to': all_countries_to,
        'cities_to': all_cities_to,
        'organisations_from': all_organisations_from,
        'organisations_to': all_organisations_to,
        'us_offices_from': all_us_offices_from,
        'us_offices_to': all_us_offices_to,
        'individuals_from': all_individuals_from,
        'individuals_to': all_individuals_to
    }