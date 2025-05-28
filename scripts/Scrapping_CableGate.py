import os
import requests
from bs4 import BeautifulSoup
from datetime import datetime
import pandas as pd

# Step 1: List PDF filenames
folder_path = 'datasets/US_Cables/cablegatepdf'
pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]
base_names = [os.path.splitext(f)[0] for f in pdf_files]

# Helper function to reformat date
def reformat_date(date_str):
    try:
        if '(' in date_str:
            weekday = date_str.split('(')[1].replace(')', '').strip().lower()
            date_part = date_str.split('(')[0].strip()
        else:
            date_part = date_str
            weekday = ""

        parsed_date = datetime.strptime(date_part, "%Y %B %d, %H:%M")
        return parsed_date.strftime(f"%m.%d.%Y_%I:%M%p_{weekday}").lower()
    except Exception as e:
        print(f"Date parsing error: {e} for date '{date_str}'")
        return date_str

# Step 2: Scrape information from a single cable
def scrape_cable_info(cable_name):
    url = f"https://wikileaks.org/plusd/cables/{cable_name}.html"
    try:
        response = requests.get(url)
        response.raise_for_status()
        print(f"Accessing {url}...")
    except requests.RequestException as e:
        print(f"Failed to access {url}: {e}")
        return None

    soup = BeautifulSoup(response.content, 'html.parser')
    info = {}

    # --- Extract Title ---
    try:
        title_row = soup.select_one("table#synopsis tr:first-of-type td[colspan='2']")
        info['Title'] = title_row.get_text(strip=True) if title_row else None
        print(f"Title: {info['Title']}")
    except Exception as e:
        print(f"Title extraction error: {e}")
        info['Title'] = None

    # --- Extract Metadata ---
    desired_fields = ['Date', 'Current Classification', 'From', 'To', 'Canonical ID', 'Character Count']
    for row in soup.select('table#synopsis tr'):
        keys = row.select('div.s_key a')
        values = row.select('div.s_val')

        for key, val in zip(keys, values):
            field_name = key.get('title', '').strip()
            field_value = val.get_text(strip=True)
            if field_name in desired_fields:
                if field_name == 'Date':
                    info[field_name] = reformat_date(field_value)
                else:
                    info[field_name] = field_value

    # --- Extract Content ---
    content_div = soup.find('div', class_='text-content')
    info['Content'] = content_div.get_text(strip=True) if content_div else None

    return info


# Step 3: Scrape and store results
all_data = []
for name in base_names[:10]:  # adjust or remove slice for full run
    data = scrape_cable_info(name)
    if data:
        data['PDF Name'] = name
        all_data.append(data)

# Step 4: Export to CSV
df = pd.DataFrame(all_data)
df.to_csv('wikileaks_scraped_data.csv', index=False)
