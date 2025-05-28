import os
import requests
from bs4 import BeautifulSoup
from datetime import datetime
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# Folder and log setup
folder_path = 'datasets/US_Cables/cablegatepdf'
csv_file = 'wikileaks_scraped_data.csv'
log_file = "processed_cables.log"

# Get PDF base names
pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]
base_names = [os.path.splitext(f)[0] for f in pdf_files]

# Load processed cables
if os.path.exists(log_file):
    with open(log_file, "r") as f:
        processed_cables = set(line.strip() for line in f)
else:
    processed_cables = set()

# Filter unprocessed
base_names = [name for name in base_names if name not in processed_cables]

# Reformat date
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

# Scrape a single cable
def scrape_cable_info(cable_name):
    url = f"https://wikileaks.org/plusd/cables/{cable_name}.html"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        print(f"Accessing {url}...")
    except requests.RequestException as e:
        print(f"Failed to access {url}: {e}")
        return None

    soup = BeautifulSoup(response.content, 'html.parser')
    info = {}

    # Title
    try:
        title_row = soup.select_one("table#synopsis tr:first-of-type td[colspan='2']")
        info['Title'] = title_row.get_text(strip=True) if title_row else None
    except Exception as e:
        print(f"Title extraction error: {e}")
        info['Title'] = None

    # Metadata
    desired_fields = ['Date', 'Current Classification', 'From', 'To', 'Canonical ID', 'Character Count']
    for row in soup.select('table#synopsis tr'):
        keys = row.select('div.s_key a')
        values = row.select('div.s_val')

        for key, val in zip(keys, values):
            field_name = key.get('title', '').strip()
            field_value = val.get_text(strip=True)
            if field_name in desired_fields:
                info[field_name] = reformat_date(field_value) if field_name == 'Date' else field_value

    # Content
    content_div = soup.find('div', class_='text-content')
    info['Content'] = content_div.get_text(strip=True) if content_div else None

    info['PDF Name'] = cable_name
    return info

# Helper to write header only once
def append_to_csv(row_data, file_path):
    df = pd.DataFrame([row_data])
    write_header = not os.path.exists(file_path) or os.stat(file_path).st_size == 0
    df.to_csv(file_path, mode='a', header=write_header, index=False)

# Parallel scrape and save incrementally
with ThreadPoolExecutor(max_workers=10) as executor:
    futures = {executor.submit(scrape_cable_info, name): name for name in base_names}
    for future in as_completed(futures):
        result = future.result()
        if result:
            append_to_csv(result, csv_file)
            with open(log_file, "a") as f:
                f.write(result['PDF Name'] + "\n")
