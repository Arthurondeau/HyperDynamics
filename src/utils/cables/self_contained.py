from src.utils.scrapping import mapping_variations_clean
import urllib3
import pandas as pd
import numpy as np
import xgi
import ast


# =============================================================================
# HELPERS
# =============================================================================

def mapping_variations_clean():
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    acr1_path_from = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/US_Cables_Clean_City/Mapping/Cleaned/acr1_mapping_fr_clean.csv"
    acr1_path_to = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/US_Cables_Clean_City/Mapping/Cleaned/acr1_mapping_to_clean.csv"
    acr2_path_from = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/US_Cables_Clean_City/Mapping/Cleaned/acr2_mapping_fr_clean.csv"
    acr2_path_to = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/US_Cables_Clean_City/Mapping/Cleaned/acr2_mapping_to_clean.csv"

    # Initialize mappings
    variation_to_country_from = {}
    variation_to_city_from = {}
    variation_to_country_to = {}
    variation_to_city_to = {}
    variation_to_us_office = {}

    all_countries_from = set()
    all_cities_from = set()
    all_countries_to = set()
    all_cities_to = set()


    all_us_offices_from = set()
    all_us_offices_to = set()


    # acr1: Country, City, Variations
    def extract_acr1(path, country_dict, city_dict, countries_set, cities_set):
        print(f"Processing acr1 from {path}")

        table = pd.read_csv(path)

        for index, row in table.iterrows():
            country = row['country']
            city = row['city']
            variations = row['variations']
            variations_list = ast.literal_eval(str(variations))

            for var in variations_list:
                country_dict[var] = country
                city_dict[var] = city
                countries_set.add(country)
                cities_set.add(city)

    # acr2/3/4: Label, Variations, [Reference]
    def extract_table_variations(path, mapping_dict, label_set):
        print(f"Processing acr2 from {path}")
        table = pd.read_csv(path)

        for index, row in table.iterrows():
            office = row['office']
            variations = row['variations']
            variations_list = ast.literal_eval(str(variations))

            for var in variations_list:
                mapping_dict[var] = office
                label_set.add(office)

    # Process acr1
    extract_acr1(acr1_path_from, variation_to_country_from, variation_to_city_from, all_countries_from, all_cities_from)
    extract_acr1(acr1_path_to, variation_to_country_to, variation_to_city_to, all_countries_to, all_cities_to)

    # Process acr2 (US Offices)
    extract_table_variations(acr2_path_from, variation_to_us_office, all_us_offices_from)
    extract_table_variations(acr2_path_to, variation_to_us_office, all_us_offices_to)



    # Sample outputs
    print("\nSample: Variation to Country (from)")
    for k, v in list(variation_to_country_from.items())[:5]:
        print(f"{k}: {v}")

    # Sample outputs
    print("\nSample: Variation to City (from)")
    for k, v in list(variation_to_city_from.items())[:5]:
        print(f"{k}: {v}")

    print("\nSample: Variation to US Office")
    for k, v in list(variation_to_us_office.items())[:5]:
        print(f"{k}: {v}")



    # Print sizes of all sets
    print("\nSizes of sets:")
    print(f"Countries (from): {len(all_countries_from)}")
    print(f"Cities (from): {len(all_cities_from)}")
    print(f"Countries (to): {len(all_countries_to)}")
    print(f"Cities (to): {len(all_cities_to)}")
    print(f"US Offices (from): {len(all_us_offices_from)}")
    print(f"US Offices (to): {len(all_us_offices_to)}")



    return {
        'country_from': variation_to_country_from,
        'city_from': variation_to_city_from,
        'country_to': variation_to_country_to,
        'city_to': variation_to_city_to,
        'us_office_map': variation_to_us_office,
        'countries_from': all_countries_from,
        'cities_from': all_cities_from,
        'countries_to': all_countries_to,
        'cities_to': all_cities_to,
        'us_offices_from': all_us_offices_from,
        'us_offices_to': all_us_offices_to,
    }


def deduplicate_preserve_order(items):
    seen = set()
    return [x for x in items if not (x in seen or seen.add(x))]


def parse_year_range(year_range_str):
    start_year, end_year = map(int, year_range_str.split('-'))
    return start_year, end_year


def extract_year_from_cable_date(cable_date_str):
    # Format: 'DD.MM.YYYY_HH:MMam/pm_dayname'
    try:
        return int(cable_date_str.split('_')[0].split('.')[2])
    except (IndexError, ValueError):
        return None


def filter_cables_by_year(cables, year_range_str):
    start_year, end_year = parse_year_range(year_range_str)
    filtered = []
    for cable in cables:
        date_str = cable.get('date')
        year = extract_year_from_cable_date(date_str)
        if year is not None and start_year <= year <= end_year:
            filtered.append(cable)
    return filtered


def build_matrices(
    H: xgi.Hypergraph,
    cable_country_entities: list,
    edge_role_mapping: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Build the W and R matrices for the EDVW hypergraph.

    W[node, edge] = 1 for all (node, edge) pairs (uniform node weights).
    R[edge, node] = 2 if the node appears as a 'To' entity in that edge,
                    1 if it appears as a 'From' entity.

    Args:
        H:                      XGI Hypergraph.
        cable_country_entities: List of entity lists, one per unique hyperedge.
        edge_role_mapping:      frozenset(entity_list) → cable direction dict.

    Returns:
        W:        (n, m) weight matrix.
        R:        (m, n) role matrix.
        node_map: dict mapping node labels to row indices.
    """
    m        = len(cable_country_entities)   # number of unique hyperedges
    n        = len(H.nodes)                  # number of nodes
    W        = np.ones([n, m])
    R        = np.zeros([m, n])
    node_map = {node: i for i, node in enumerate(H.nodes)}

    for i, entity_list in enumerate(cable_country_entities):
        edge_key   = frozenset(entity_list)
        cable_dict = edge_role_mapping[edge_key]

        for entity, directions in cable_dict.items():
            if entity in node_map:
                node_index       = node_map[entity]
                R[i, node_index] = 2 if 'To' in directions else 1

    print(f"Number of edges in the hypergraph: {len(H.edges)}")
    print(f"Number of nodes in the hypergraph: {len(H.nodes)}")
    print(f"Shape of R: {R.shape}")
    print(f"Shape of W: {W.shape}")

    return W, R, node_map


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def build_hypergraph(
    file_path: str,
    timespan: str  = "2000-2012",
    unclassified: bool = False,
):
    # --- Load data ---
    dataframe = pd.read_csv(file_path)
    print('timespan', timespan)

    # --- Entity mappings ---
    (
        variation_to_country_from,
        variation_to_city_from,
        variation_to_country_to,
        variation_to_city_to,
        variation_to_us_office,
        all_countries_from,
        all_cities_from,
        all_countries_to,
        all_cities_to,
        all_us_offices_from,
        all_us_offices_to,
    ) = (result := mapping_variations_clean()).values()

    # Sort all entity lists for consistent matching
    all_countries_from  = sorted(all_countries_from)
    all_countries_to    = sorted(all_countries_to)
    all_cities_from     = sorted(all_cities_from)
    all_cities_to       = sorted(all_cities_to)
    all_us_offices_from = sorted(all_us_offices_from)
    all_us_offices_to   = sorted(all_us_offices_to)

    # --- State containers ---
    cables_with_entities         = []   # list of dicts, each representing a cable
    cables_with_ID               = {}
    irregularities               = []
    counter_group_irregularities = 0

    # --- Optional classification filter ---
    if unclassified:
        dataframe = dataframe[
            dataframe['Current Classification'].isin(
                ['UNCLASSIFIED', 'UNCLASSIFIED,FOR OFFICIAL USE ONLY']
            )
        ]

    # -------------------------------------------------------------------------
    # Cable parsing
    # -------------------------------------------------------------------------
    start_year, end_year = parse_year_range(timespan)

    for _, cable in dataframe.iterrows():

        date_str = cable.get('Date')
        year     = extract_year_from_cable_date(date_str)

        if year is None or not (start_year <= year <= end_year):
            continue

        cable_entities_dict = {}
        combined_entities   = []   # kept for backward compatibility with hypergraph creation
        canonical_id        = cable.get('Canonical ID', 'UNKNOWN_ID')
        date                = cable.get('Date', 'UNKNOWN_DATE')

        for direction in ['From', 'To']:
            raw_value    = str(cable.get(direction, ''))
            raw_entities = [e.strip() for e in raw_value.split('|') if e.strip()]

            for raw_e in raw_entities:
                matched        = False
                matched_entity = None
                e              = raw_e.strip()

                # Step 1: Known sets
                if direction == 'From' and e in all_us_offices_from:
                    matched_entity = e
                    matched = True
                elif direction == 'To' and e in all_us_offices_to:
                    matched_entity = e
                    matched = True

                if matched:
                    if matched_entity in cable_entities_dict:
                        if direction not in cable_entities_dict[matched_entity]:
                            cable_entities_dict[matched_entity].append(direction)
                    else:
                        cable_entities_dict[matched_entity] = [direction]
                    combined_entities.append(matched_entity)
                    continue

                # Step 2: Variation mappings
                if e in variation_to_city_from:
                    matched_entity = variation_to_city_from[e]
                    matched = True
                elif e in variation_to_city_to:
                    matched_entity = variation_to_city_to[e]
                    matched = True
                elif e in variation_to_us_office:
                    matched_entity = variation_to_us_office[e]
                    matched = True

                if matched:
                    if matched_entity in cable_entities_dict:
                        if direction not in cable_entities_dict[matched_entity]:
                            cable_entities_dict[matched_entity].append(direction)
                    else:
                        cable_entities_dict[matched_entity] = [direction]
                    combined_entities.append(matched_entity)
                    continue

                # Step 3: Partial match fallback (in-string matching)
                candidates   = all_cities_from if direction == 'From' else all_cities_to
                matches      = [city for city in candidates if city in e]
                matched_city = min(matches, key=len) if matches else None

                if matched_city:
                    matched_entity = matched_city
                    matched        = True

                if matched:
                    if matched_entity in cable_entities_dict:
                        if direction not in cable_entities_dict[matched_entity]:
                            cable_entities_dict[matched_entity].append(direction)
                    else:
                        cable_entities_dict[matched_entity] = [direction]
                    combined_entities.append(matched_entity)
                    continue

                # Step 5: Log unmatched entities
                if not matched and raw_e != '-- N/A or Blank --':
                    irregularities.append(raw_e)

        # Only keep cables with multiple entities
        if len(cable_entities_dict) > 1:
            cables_with_entities.append(cable_entities_dict)
            cables_with_ID[canonical_id] = cable_entities_dict

    print(f"Total cables processed:     {len(cables_with_entities)}")
    print(f"Total cables IDs processed: {len(cables_with_ID)}")

    # -------------------------------------------------------------------------
    # Hypergraph construction
    # -------------------------------------------------------------------------
    edge_role_mapping      = {}
    edge_ID_mapping        = {}
    cable_country_entities = []
    seen_hyperedges        = set()

    for ID, cable_dict in cables_with_ID.items():
        entity_list = deduplicate_preserve_order(sorted(cable_dict.keys()))
        edge_key    = frozenset(entity_list)

        if edge_key in seen_hyperedges:
            continue

        if len(entity_list) < 2:
            print(f"Skipping cable with ID {ID} due to insufficient entities: {entity_list}")
            continue

        seen_hyperedges.add(edge_key)
        edge_role_mapping[edge_key] = cable_dict
        edge_ID_mapping[edge_key]   = ID
        cable_country_entities.append(entity_list)

    H = xgi.Hypergraph()
    H.add_edges_from(cable_country_entities)

    print(f"US Cables High-level Hypergraph created with {len(cable_country_entities)} hyperedges.")
    print(f"Number of nodes in country hypergraph: {len(H.nodes)}")
    print(f"Found {len(irregularities)} irregularities in entity matching.")
    print(f"Unique irregularities count: {len(set(irregularities))}")
    print("Unique irregularities:", pd.DataFrame(irregularities).value_counts())
    print("Number of irregularities in group destinations:", counter_group_irregularities)

    # Debug: show first 3 cables
    print("\nExample of cables_with_entities structure:")
    for i, cable_dict in enumerate(cables_with_entities[:3]):
        print(f"  Cable {i}: {cable_dict}")

    # -------------------------------------------------------------------------
    # Transition matrices
    # -------------------------------------------------------------------------
    W, R, node_map = build_matrices(H, cable_country_entities, edge_role_mapping)

    return [H], R, W, edge_role_mapping, node_map, edge_ID_mapping


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    H_list, R, W, edge_role_mapping, node_map, edge_ID_mapping = build_hypergraph(
        file_path    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/US_Cables_Clean_City/wikileaks_scraped_data_recovery.csv",
        timespan     = "2000-2012",
        unclassified = False,
    )

    print("\nDone.")
    print(f"  Hypergraph nodes : {len(H_list[0].nodes)}")
    print(f"  Hypergraph edges : {len(H_list[0].edges)}")
    print(f"  R shape          : {R.shape}")
    print(f"  W shape          : {W.shape}")