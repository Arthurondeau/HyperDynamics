import xgi as xgi
import pandas as pd
import os
import warnings
from src.utils.scrapping import mapping_variations, mapping_variations_clean
from omegaconf import DictConfig
import numpy as np
from scipy.special import comb
import matplotlib.pyplot as plt
import random
from math import comb, log, floor
from tqdm import tqdm
from collections import Counter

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
        date_str = cable.get('date')  # assumes date field is under 'date'
        year = extract_year_from_cable_date(date_str)
        if year is not None and start_year <= year <= end_year:
            filtered.append(cable)
    return filtered


def create_synthetic_hypergraph(path_folder: str, dataset_name: str, cfg: DictConfig) -> tuple :
    import xgi # Necessary because of Jobslist

    # Params init
    n = cfg["networks"][dataset_name]["n"]
    min_order  = cfg["networks"][dataset_name]["min_order"]
    max_order  = cfg["networks"][dataset_name]["max_order"]
    order_step = cfg["networks"][dataset_name]["order_step"]        
    k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
    l = cfg["networks"][dataset_name]["l"]# Overlap between edges
    p_min = cfg["networks"][dataset_name]["p_min"] # The rewiring probability
    p_max = cfg["networks"][dataset_name]["p_max"] # The rewiring probability
    nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]

    
    plist = np.logspace(np.log10(p_min), np.log10(p_max), num=nb_p_values)
    orders_list = np.arange(min_order,max_order+1,step=order_step)

    seed = cfg["networks"][dataset_name]["seed"]
    Hlist = []
    for p in plist:
        H_union = xgi.Hypergraph()
        for i, d in enumerate(orders_list):
            H_union.add_edges_from(xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed).edges.members())
        Hlist.append(H_union)
    return Hlist, None, None, None, None, None

def create_hypergraph(path_folder: str, dataset_name: str, cfg: DictConfig) -> xgi.Hypergraph:
    import xgi as xgi

    allowed_datasets = {
        'US_Cables', 'WORLDREP', 'US_Cables_Unclassified',
        'US_Cables_Clean', 'US_Cables_Clean_Ind',
        'US_Cables_Clean_Country', 'US_Cables_Clean_City',
        'US_Cables_Clean_City_test', 'US_Cables_Clean_Country_Ind',
        'US_Cables_Clean_City_Ind'
    }

    if dataset_name in allowed_datasets:
        print('allowed dataset selected:', dataset_name)
        # Load the CSV file
        print('Loading dataset from folder:', path_folder)
        csv_files = [f for f in os.listdir(path_folder) if f.endswith('.csv')]
        
        if len(csv_files) != 1:
            raise ValueError(f"The folder must contain exactly one CSV file, but found {len(csv_files)}.")

        file_path = os.path.join(path_folder, csv_files[0])
        dataframe = pd.read_csv(file_path)

    if dataset_name == 'WORLDREP':
        countries_groups = []
        for event_id, group in dataframe.groupby("EventID"):
            countries = group[["Country1", "Country2"]].values.flatten()
            countries = [country for country in countries if pd.notna(country)]
            countries_groups.append(countries)

        H = xgi.Hypergraph()
        H.add_edges_from(countries_groups)
        print(f"Hypergraph created with {len(countries_groups)} hyperedges.")
        return [H], None, None, None, None

    elif dataset_name == 'US_Cables' or dataset_name == 'US_Cables_Unclassified':
        (
            variation_to_country_from,
            variation_to_city_from,
            variation_to_country_to,
            variation_to_city_to,
            variation_to_us_office,
            variation_to_organisation,
            variation_to_individual,
            all_countries_from,
            all_cities_from,
            all_countries_to,
            all_cities_to,
            all_organisations_from,
            all_organisations_to,
            all_us_offices_from,
            all_us_offices_to,
            all_individuals_from,
            all_individuals_to
        ) = (
            result := mapping_variations()
        ).values()
        
        # List of dictionaries, each representing a cable
        cables_with_entities = []
        cables_with_ID = {}
        counter_group_irregularities = 0
        irregularities = []

        timespan = cfg['networks'][dataset_name]['timespan']
        print('timespan', timespan)

        if dataset_name == 'US_Cables_Unclassified':
            # Filter out rows with 'Current Classification' not in the allowed values
            dataframe = dataframe[dataframe['Current Classification'].isin(['UNCLASSIFIED', 'UNCLASSIFIED,FOR OFFICIAL USE ONLY'])]
        for _, cable in dataframe.iterrows():

            date_str = cable.get('Date')  # assumes date field is under 'date'
            year = extract_year_from_cable_date(date_str)
            start_year, end_year = parse_year_range(timespan)

            if year is not None and start_year <= year <= end_year:
                # Dictionary for this cable where keys are entities and values are directions
                cable_entities_dict = {}
                combined_entities = []  # Keep for backward compatibility with hypergraph creation
                canonical_id = cable.get('Canonical ID', 'UNKNOWN_ID')
                date = cable.get('Date', 'UNKNOWN_DATE')
                for direction in ['From', 'To']:
                    raw_value = str(cable.get(direction, ''))
                    raw_entities = [e.strip() for e in raw_value.split('|') if e.strip()]
                    
                    for raw_e in raw_entities:
                        matched = False
                        matched_entity = None
                        
                        # Special case: Group Destinations => interpret as a city
                        if raw_e.startswith("Group Destinations "):
                            city_name = raw_e[len("Group Destinations "):].strip()
                            if direction == 'From':
                                if city_name in all_cities_from:
                                    matched_entity = city_name
                                    matched = True
                            else:
                                if city_name in all_cities_to:
                                    matched_entity = city_name
                                    matched = True
                            if not matched:
                                counter_group_irregularities += 1
                            if matched_entity:
                                # Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                            continue

                        e = raw_e.strip()

                        # Step 1: Known sets
                        if direction == 'From':
                            if e in all_countries_from or e in all_organisations_from or e in all_us_offices_from or e in all_individuals_from:
                                matched_entity = e
                                matched = True
                        else:
                            if e in all_countries_to or e in all_organisations_to or e in all_us_offices_to or e in all_individuals_to:
                                matched_entity = e
                                matched = True
                        if matched:
                            # NEW: Store entity with its direction
                            if matched_entity in cable_entities_dict:
                                if direction not in cable_entities_dict[matched_entity]:
                                    cable_entities_dict[matched_entity].append(direction)
                            else:
                                cable_entities_dict[matched_entity] = [direction]
                            combined_entities.append(matched_entity)
                            continue

                        # Step 2: Variation mappings
                        if e in variation_to_country_from:
                            matched_entity = variation_to_country_from[e]
                            matched = True
                        elif e in variation_to_country_to:
                            matched_entity = variation_to_country_to[e]
                            matched = True
                        elif e in variation_to_organisation:
                            matched_entity = variation_to_organisation[e]
                            matched = True
                        elif e in variation_to_us_office:
                            matched_entity = variation_to_us_office[e]
                            matched = True
                        elif e in variation_to_individual:
                            matched_entity = variation_to_individual[e]
                            matched = True
                        if matched:
                            # NEW: Store entity with its direction
                            if matched_entity in cable_entities_dict:
                                if direction not in cable_entities_dict[matched_entity]:
                                    cable_entities_dict[matched_entity].append(direction)
                            else:
                                cable_entities_dict[matched_entity] = [direction]
                            combined_entities.append(matched_entity)
                            continue

                        # Step 3: Partial match fallback using in-string matching
                        if direction == 'From':
                            matched_country = next((country for country in all_countries_from if country in e), None)
                        else:
                            matched_country = next((country for country in all_countries_to if country in e), None)
                        if matched_country:
                            matched_entity = matched_country
                            matched = True
                            # NEW: Store entity with its direction
                            if matched_entity in cable_entities_dict:
                                if direction not in cable_entities_dict[matched_entity]:
                                    cable_entities_dict[matched_entity].append(direction)
                            else:
                                cable_entities_dict[matched_entity] = [direction]
                            combined_entities.append(matched_entity)
                            continue

                        # Step 4: Hardcoded exceptions
                        hardcoded_mappings = {
                            "NATO - European Union Cooperative": "NATO",
                            'Côte d''Ivoire Abidjan': "Côte d'Ivoire",
                            'RUEUITH TLO ANKARA TU': "Turkey",
                            'Europe U.S. Mission to European Union (formerly EC) (Brussels)': "U.S. Mission to European Union (formerly EC) (Brussels)",
                            'RUAYJAA CTF': "Task Force Seven Two",
                            'RUEHPS USOFFICE PRISTINA': "United States National Intelligence Cell"
                        }
                        
                        if e in hardcoded_mappings:
                            matched_entity = hardcoded_mappings[e]
                            matched = True
                        elif 'Ivoire Abidjan' in e:
                            matched_entity = "Côte d'Ivoire"
                            matched = True
                            
                        if matched:
                            # NEW: Store entity with its direction
                            if matched_entity in cable_entities_dict:
                                if direction not in cable_entities_dict[matched_entity]:
                                    cable_entities_dict[matched_entity].append(direction)
                            else:
                                cable_entities_dict[matched_entity] = [direction]
                            combined_entities.append(matched_entity)
                            continue

                        # Step 5: Final warning only if nothing matched
                        if not matched and raw_e != '-- N/A or Blank --':
                            irregularities.append(raw_e)

                # Add this cable's entity dictionary to the list
                if len(cable_entities_dict) > 1: # Only add if there are multiple entities
                    cables_with_entities.append(cable_entities_dict)
                    cables_with_ID[canonical_id] = cable_entities_dict
        print(f"Total cables processed: {len(cables_with_entities)}")
        print(f"Total cables IDs processed: {len(cables_with_ID)}")
        # Create combined_entities for hypergraph (backward compatibility)
        edge_role_mapping = {}
        cable_country_entities = []
        edge_ID_mapping = {}

        # DEPRECATED: Use cables_with_ID directly
        """
        for cable_dict in cables_with_entities:
            edge_role_mapping[frozenset(deduplicate_preserve_order(cable_dict.keys()))] = cable_dict
            cable_country_entities.append(deduplicate_preserve_order(list(cable_dict.keys())))
        """
        # DEPRECATED: COULD INDUCE IRREGULARITIES IF CABLES HAVE SAME ENTITIES BUT DIFFERENT DIRECTIONS
        """
        for ID,cable_dict in cables_with_ID.items():
            edge_role_mapping[frozenset(deduplicate_preserve_order(cable_dict.keys()))] = cable_dict
            cable_country_entities.append(deduplicate_preserve_order(list(cable_dict.keys())))
            edge_ID_mapping[frozenset(deduplicate_preserve_order(cable_dict.keys()))] = ID
        """ 
        seen_hyperedges = set()

        for ID, cable_dict in cables_with_ID.items():
            entity_list = deduplicate_preserve_order(list(cable_dict.keys()))
            edge_key = frozenset(entity_list)

            if edge_key in seen_hyperedges:
                continue  # skip duplicates

            seen_hyperedges.add(edge_key)
            edge_role_mapping[edge_key] = cable_dict
            cable_country_entities.append(entity_list)
            edge_ID_mapping[edge_key] = ID

        # Create country-level hypergraph
        H = xgi.Hypergraph()
        H.add_edges_from(cable_country_entities)

        print(f"US Cables High-level Hypergraph created with {len(cable_country_entities)} hyperedges.")
        print(f"Number of nodes in country hypergraph: {len(H.nodes)}")
        print(f"Found {len(irregularities)} irregularities in entity matching.")
        print(f"Unique irregularities count: {len(set(irregularities))}")
        print("Unique irregularities:", pd.DataFrame(irregularities).value_counts())
        print("Number of irregularities in group destinations", counter_group_irregularities)

        # Print example of the new structure
        print("\nExample of cables_with_entities structure:")
        for i, cable_dict in enumerate(cables_with_entities[:3]):  # Show first 3 original cables
            print(f"Cable {i}: {cable_dict}")

        # Compute Transition Matrix for Random Walk on EDVW Hypergraph
        m = len(cable_country_entities)  # Number of unique hyperedges
        n = len(H.nodes)  # Number of nodes

        if cfg.networks.EDVW_params.W_type == 'uniform':
            W = np.ones([n, m])
        else:
            W = np.zeros([n, m])

        if cfg.networks.EDVW_params.EDVW:
            R = np.zeros([m, n])
            node_map = {node: i for i, node in enumerate(H.nodes)}

            for i, entity_list in enumerate(cable_country_entities):
                edge_key = frozenset(entity_list)
                cable_dict = edge_role_mapping[edge_key]

                for entity, directions in cable_dict.items():
                    if entity in node_map:
                        node_index = node_map[entity]
                        if 'To' in directions:
                            R[i, node_index] = 2
                        else:
                            R[i, node_index] = 1

            print(f"Number of edges in the hypergraph: {len(H.edges)}")
            print(f"Number of nodes in the hypergraph: {len(H.nodes)}")
            print('Shape of R:', R.shape)
            print('Shape of W:', W.shape)

            return [H], R, W, edge_role_mapping, node_map, edge_ID_mapping
        else:
            print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
            return [H], None, W, edge_role_mapping, node_map, edge_ID_mapping

    elif dataset_name == 'US_Cables_Clean' or dataset_name == 'US_Cables_Clean_Ind':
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
            ) = (
                result := mapping_variations_clean()
            ).values()
            # Add this sorting block:
            all_countries_from = sorted(all_countries_from)
            all_countries_to = sorted(all_countries_to)
            all_cities_from = sorted(all_cities_from)
            all_cities_to = sorted(all_cities_to)
            all_us_offices_from = sorted(all_us_offices_from)
            all_us_offices_to = sorted(all_us_offices_to)
            # List of dictionaries, each representing a cable
            cables_with_entities = []
            cables_with_ID = {}
            counter_group_irregularities = 0
            irregularities = []

            timespan = cfg['networks'][dataset_name]['timespan']
            print('timespan', timespan)

            if dataset_name == 'US_Cables_Unclassified':
                # Filter out rows with 'Current Classification' not in the allowed values
                dataframe = dataframe[dataframe['Current Classification'].isin(['UNCLASSIFIED', 'UNCLASSIFIED,FOR OFFICIAL USE ONLY'])]
            for _, cable in dataframe.iterrows():

                date_str = cable.get('Date')  # assumes date field is under 'date'
                year = extract_year_from_cable_date(date_str)
                start_year, end_year = parse_year_range(timespan)

                if year is not None and start_year <= year <= end_year:
                    # Dictionary for this cable where keys are entities and values are directions
                    cable_entities_dict = {}
                    combined_entities = []  # Keep for backward compatibility with hypergraph creation
                    canonical_id = cable.get('Canonical ID', 'UNKNOWN_ID')
                    date = cable.get('Date', 'UNKNOWN_DATE')
                    for direction in ['From', 'To']:
                        raw_value = str(cable.get(direction, ''))
                        raw_entities = [e.strip() for e in raw_value.split('|') if e.strip()]
                        
                        for raw_e in raw_entities:
                            matched = False
                            matched_entity = None

                            e = raw_e.strip()
                            # Step 1: Known sets
                            if direction == 'From':
                                if e in all_countries_from or e in all_us_offices_from:
                                    matched_entity = e
                                    matched = True
                            else:
                                if e in all_countries_to or e in all_us_offices_to:
                                    matched_entity = e
                                    matched = True
                            if matched:
                                # NEW: Store entity with its direction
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
                                # NEW: Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                                continue

                            # Step 3: Partial match fallback using in-string matching
                            if direction == 'From':
                                matches = [city for city in all_cities_from if city in e]
                            else:
                                matches = [city for city in all_cities_to if city in e]
                            matched_city = min(matches, key=len) if matches else None
                            if matched_city:
                                matched_entity = matched_city
                                matched = True

                                
                            if matched:
                                # NEW: Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                                continue

                            # Step 5: Final warning only if nothing matched
                            if not matched and raw_e != '-- N/A or Blank --':
                                irregularities.append(raw_e)

                    # Add this cable's entity dictionary to the list
                    if len(cable_entities_dict) > 1: # Only add if there are multiple entities
                        cables_with_entities.append(cable_entities_dict)
                        cables_with_ID[canonical_id] = cable_entities_dict
            print(f"Total cables processed: {len(cables_with_entities)}")
            print(f"Total cables IDs processed: {len(cables_with_ID)}")
            # Create combined_entities for hypergraph (backward compatibility)
            edge_role_mapping = {}
            cable_country_entities = []
            edge_ID_mapping = {}

            seen_hyperedges = set()

            for ID, cable_dict in cables_with_ID.items():
                entity_list = deduplicate_preserve_order(sorted(cable_dict.keys()))
                edge_key = frozenset(entity_list)

                if edge_key in seen_hyperedges:
                    continue  # skip duplicates
                if len(entity_list) < 2:
                    print(f"Skipping cable with ID {ID} due to insufficient entities: {entity_list}")
                    continue
                seen_hyperedges.add(edge_key)
                edge_role_mapping[edge_key] = cable_dict
                cable_country_entities.append(entity_list)
                edge_ID_mapping[edge_key] = ID

            # Create embassy/consulate-level hypergraph
            H = xgi.Hypergraph()
            H.add_edges_from(cable_country_entities)

            print(f"US Cables High-level Hypergraph created with {len(cable_country_entities)} hyperedges.")
            print(f"Number of nodes in country hypergraph: {len(H.nodes)}")
            print(f"Found {len(irregularities)} irregularities in entity matching.")
            print(f"Unique irregularities count: {len(set(irregularities))}")
            print("Unique irregularities:", pd.DataFrame(irregularities).value_counts())
            print("Number of irregularities in group destinations", counter_group_irregularities)

            # Print example of the new structure
            print("\nExample of cables_with_entities structure:")
            for i, cable_dict in enumerate(cables_with_entities[:3]):  # Show first 3 original cables
                print(f"Cable {i}: {cable_dict}")

            # Compute Transition Matrix for Random Walk on EDVW Hypergraph
            m = len(cable_country_entities)  # Number of unique hyperedges
            n = len(H.nodes)  # Number of nodes

            if cfg.networks.EDVW_params.W_type == 'uniform':
                W = np.ones([n, m])
            else:
                W = np.zeros([n, m])

            if cfg.networks.EDVW_params.EDVW:
                R = np.zeros([m, n])
                node_map = {node: i for i, node in enumerate(H.nodes)}

                for i, entity_list in enumerate(cable_country_entities):
                    edge_key = frozenset(entity_list)
                    cable_dict = edge_role_mapping[edge_key]

                    for entity, directions in cable_dict.items():
                        if entity in node_map:
                            node_index = node_map[entity]
                            if 'To' in directions:
                                R[i, node_index] = 2
                            else:
                                R[i, node_index] = 1

                print(f"Number of edges in the hypergraph: {len(H.edges)}")
                print(f"Number of nodes in the hypergraph: {len(H.nodes)}")
                print(f"Largest hypergedge: {max(H.edges.size.asdict().keys())}")
                print('Shape of R:', R.shape)
                print('Shape of W:', W.shape)

                return [H], R, W, edge_role_mapping, node_map, edge_ID_mapping
            else:
                print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
                return [H], None, W, edge_role_mapping, node_map, edge_ID_mapping
            
    elif dataset_name == 'US_Cables_Clean_Country' or dataset_name == 'US_Cables_Clean_Ind_Country':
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
            ) = (
                result := mapping_variations_clean()
            ).values()
            # Add this sorting block:
            all_countries_from = sorted(all_countries_from)
            all_countries_to = sorted(all_countries_to)
            all_cities_from = sorted(all_cities_from)
            all_cities_to = sorted(all_cities_to)
            all_us_offices_from = sorted(all_us_offices_from)
            all_us_offices_to = sorted(all_us_offices_to)
            # List of dictionaries, each representing a cable
            cables_with_entities = []
            cables_with_ID = {}
            counter_group_irregularities = 0
            irregularities = []

            timespan = cfg['networks'][dataset_name]['timespan']
            print('timespan', timespan)

            if dataset_name == 'US_Cables_Unclassified':
                # Filter out rows with 'Current Classification' not in the allowed values
                dataframe = dataframe[dataframe['Current Classification'].isin(['UNCLASSIFIED', 'UNCLASSIFIED,FOR OFFICIAL USE ONLY'])]
            for _, cable in dataframe.iterrows():
                date_str = cable.get('Date')  # assumes date field is under 'date'
                year = extract_year_from_cable_date(date_str)
                start_year, end_year = parse_year_range(timespan)

                if year is not None and start_year <= year <= end_year:
                    # Dictionary for this cable where keys are entities and values are directions
                    cable_entities_dict = {}
                    combined_entities = []  # Keep for backward compatibility with hypergraph creation
                    canonical_id = cable.get('Canonical ID', 'UNKNOWN_ID')
                    date = cable.get('Date', 'UNKNOWN_DATE')
                    for direction in ['From', 'To']:
                        raw_value = str(cable.get(direction, ''))
                        raw_entities = [e.strip() for e in raw_value.split('|') if e.strip()]
                        
                        for raw_e in raw_entities:
                            matched = False
                            matched_entity = None

                            e = raw_e.strip()
                            # Step 1: Known sets
                            if direction == 'From':
                                if e in all_us_offices_from:
                                    matched_entity = e
                                    matched = True
                            else:
                                if e in all_us_offices_to:
                                    matched_entity = e
                                    matched = True
                            if matched:
                                # NEW: Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                                continue

                            # Step 2: Variation mappings
                            if e in variation_to_country_from:
                                matched_entity = variation_to_country_from[e]
                                matched = True
                            elif e in variation_to_country_to:
                                matched_entity = variation_to_country_to[e]
                                matched = True
                            elif e in variation_to_us_office:
                                matched_entity = variation_to_us_office[e]
                                matched = True

                            if matched:
                                # NEW: Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                                continue

                            # Step 3: Partial match fallback using in-string matching
                            if direction == 'From':
                                matches = [country for country in all_countries_from if country in e]
                            else:
                                matches = [country for country in all_countries_to if country in e]
                            matched_country = min(matches, key=len) if matches else None
                            if matched_country:
                                matched_entity = matched_country
                                matched = True

                                
                            if matched:
                                # NEW: Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                                continue

                            # Step 5: Final warning only if nothing matched
                            if not matched and raw_e != '-- N/A or Blank --':
                                irregularities.append(raw_e)

                    # Add this cable's entity dictionary to the list
                    if len(cable_entities_dict) > 1: # Only add if there are multiple entities
                        cables_with_entities.append(cable_entities_dict)
                        cables_with_ID[canonical_id] = cable_entities_dict
            print(f"Total cables processed: {len(cables_with_entities)}")
            print(f"Total cables IDs processed: {len(cables_with_ID)}")
            # Create combined_entities for hypergraph (backward compatibility)
            edge_role_mapping = {}
            cable_country_entities = []
            edge_ID_mapping = {}

            seen_hyperedges = set()

            for ID, cable_dict in cables_with_ID.items():
                entity_list = deduplicate_preserve_order(sorted(cable_dict.keys()))
                edge_key = frozenset(entity_list)

                if edge_key in seen_hyperedges:
                    continue  # skip duplicates
                if len(entity_list) < 2:
                    print(f"Skipping cable with ID {ID} due to insufficient entities: {entity_list}")
                    continue
                seen_hyperedges.add(edge_key)
                edge_role_mapping[edge_key] = cable_dict
                cable_country_entities.append(entity_list)
                edge_ID_mapping[edge_key] = ID

            # Create embassy/consulate-level hypergraph
            H = xgi.Hypergraph()
            H.add_edges_from(cable_country_entities)

            print(f"US Cables High-level Hypergraph created with {len(cable_country_entities)} hyperedges.")
            print(f"Number of nodes in country hypergraph: {len(H.nodes)}")
            print(f"Found {len(irregularities)} irregularities in entity matching.")
            print(f"Unique irregularities count: {len(set(irregularities))}")
            print("Unique irregularities:", pd.DataFrame(irregularities).value_counts())
            print("Number of irregularities in group destinations", counter_group_irregularities)

            # Print example of the new structure
            print("\nExample of cables_with_entities structure:")
            for i, cable_dict in enumerate(cables_with_entities[:3]):  # Show first 3 original cables
                print(f"Cable {i}: {cable_dict}")

            # Compute Transition Matrix for Random Walk on EDVW Hypergraph
            m = len(cable_country_entities)  # Number of unique hyperedges
            n = len(H.nodes)  # Number of nodes

            if cfg.networks.EDVW_params.W_type == 'uniform':
                W = np.ones([n, m])
            else:
                W = np.zeros([n, m])

            if cfg.networks.EDVW_params.EDVW:
                R = np.zeros([m, n])
                node_map = {node: i for i, node in enumerate(H.nodes)}

                for i, entity_list in enumerate(cable_country_entities):
                    edge_key = frozenset(entity_list)
                    cable_dict = edge_role_mapping[edge_key]

                    for entity, directions in cable_dict.items():
                        if entity in node_map:
                            node_index = node_map[entity]
                            if 'To' in directions:
                                R[i, node_index] = 2
                            else:
                                R[i, node_index] = 1

                print(f"Number of edges in the hypergraph: {len(H.edges)}")
                print(f"Number of nodes in the hypergraph: {len(H.nodes)}")
                print('Shape of R:', R.shape)
                print('Shape of W:', W.shape)

                return [H], R, W, edge_role_mapping, node_map, edge_ID_mapping
            else:
                print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
                return [H], None, W, edge_role_mapping, node_map, edge_ID_mapping

    elif dataset_name == 'US_Cables_Clean_City' or dataset_name == 'US_Cables_Clean_City_Ind' or dataset_name == 'US_Cables_Clean_City_test':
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
            ) = (
                result := mapping_variations_clean()
            ).values()
            # Add this sorting block:
            all_countries_from = sorted(all_countries_from)
            all_countries_to = sorted(all_countries_to)
            all_cities_from = sorted(all_cities_from)
            all_cities_to = sorted(all_cities_to)
            all_us_offices_from = sorted(all_us_offices_from)
            all_us_offices_to = sorted(all_us_offices_to)
            # List of dictionaries, each representing a cable
            cables_with_entities = []
            cables_with_ID = {}
            counter_group_irregularities = 0
            irregularities = []

            timespan = cfg['networks'][dataset_name]['timespan']
            print('timespan', timespan)

            if dataset_name == 'US_Cables_Unclassified':
                # Filter out rows with 'Current Classification' not in the allowed values
                dataframe = dataframe[dataframe['Current Classification'].isin(['UNCLASSIFIED', 'UNCLASSIFIED,FOR OFFICIAL USE ONLY'])]
            for _, cable in dataframe.iterrows():

                date_str = cable.get('Date')  # assumes date field is under 'date'
                year = extract_year_from_cable_date(date_str)
                start_year, end_year = parse_year_range(timespan)

                if year is not None and start_year <= year <= end_year:
                    # Dictionary for this cable where keys are entities and values are directions
                    cable_entities_dict = {}
                    combined_entities = []  # Keep for backward compatibility with hypergraph creation
                    canonical_id = cable.get('Canonical ID', 'UNKNOWN_ID')
                    date = cable.get('Date', 'UNKNOWN_DATE')
                    for direction in ['From', 'To']:
                        raw_value = str(cable.get(direction, ''))
                        raw_entities = [e.strip() for e in raw_value.split('|') if e.strip()]
                        
                        for raw_e in raw_entities:
                            matched = False
                            matched_entity = None

                            e = raw_e.strip()
                            # Step 1: Known sets
                            if direction == 'From':
                                if e in all_us_offices_from:
                                    matched_entity = e
                                    matched = True
                            else:
                                if e in all_us_offices_to:
                                    matched_entity = e
                                    matched = True
                            if matched:
                                # NEW: Store entity with its direction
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
                                # NEW: Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                                continue

                            # Step 3: Partial match fallback using in-string matching
                            if direction == 'From':
                                matches = [city for city in all_cities_from if city in e]
                            else:
                                matches = [city for city in all_cities_to if city in e]
                            matched_city = min(matches, key=len) if matches else None
                            if matched_city:
                                matched_entity = matched_city
                                matched = True

                                
                            if matched:
                                # NEW: Store entity with its direction
                                if matched_entity in cable_entities_dict:
                                    if direction not in cable_entities_dict[matched_entity]:
                                        cable_entities_dict[matched_entity].append(direction)
                                else:
                                    cable_entities_dict[matched_entity] = [direction]
                                combined_entities.append(matched_entity)
                                continue

                            # Step 5: Final warning only if nothing matched
                            if not matched and raw_e != '-- N/A or Blank --':
                                irregularities.append(raw_e)

                    # Add this cable's entity dictionary to the list
                    if len(cable_entities_dict) > 1: # Only add if there are multiple entities
                        cables_with_entities.append(cable_entities_dict)
                        cables_with_ID[canonical_id] = cable_entities_dict
            print(f"Total cables processed: {len(cables_with_entities)}")
            print(f"Total cables IDs processed: {len(cables_with_ID)}")
            # Create combined_entities for hypergraph (backward compatibility)
            edge_role_mapping = {}
            cable_country_entities = []
            edge_ID_mapping = {}

            seen_hyperedges = set()
            for ID, cable_dict in cables_with_ID.items():
                entity_list = deduplicate_preserve_order(sorted(cable_dict.keys()))
                edge_key = frozenset(entity_list)
                if edge_key in seen_hyperedges:
                    continue  # skip duplicates
                if len(entity_list) < 2:
                    print(f"Skipping cable with ID {ID} due to insufficient entities: {entity_list}")
                    continue
                seen_hyperedges.add(edge_key)
                edge_role_mapping[edge_key] = cable_dict
                cable_country_entities.append(entity_list)
                edge_ID_mapping[edge_key] = ID

            # Create embassy/consulate-level hypergraph
            H = xgi.Hypergraph()
            H.add_edges_from(cable_country_entities)

            print(f"US Cables High-level Hypergraph created with {len(cable_country_entities)} hyperedges.")
            print(f"Number of nodes in country hypergraph: {len(H.nodes)}")
            print(f"Found {len(irregularities)} irregularities in entity matching.")
            print(f"Unique irregularities count: {len(set(irregularities))}")
            print("Unique irregularities:", pd.DataFrame(irregularities).value_counts())
            print("Number of irregularities in group destinations", counter_group_irregularities)

            # Print example of the new structure
            print("\nExample of cables_with_entities structure:")
            for i, cable_dict in enumerate(cables_with_entities[:3]):  # Show first 3 original cables
                print(f"Cable {i}: {cable_dict}")

            # Compute Transition Matrix for Random Walk on EDVW Hypergraph
            m = len(cable_country_entities)  # Number of unique hyperedges
            n = len(H.nodes)  # Number of nodes

            if cfg.networks.EDVW_params.W_type == 'uniform':
                W = np.ones([n, m])
            else:
                W = np.zeros([n, m])

            if cfg.networks.EDVW_params.EDVW:
                R = np.zeros([m, n])
                node_map = {node: i for i, node in enumerate(H.nodes)}

                for i, entity_list in enumerate(cable_country_entities):
                    edge_key = frozenset(entity_list)
                    cable_dict = edge_role_mapping[edge_key]

                    for entity, directions in cable_dict.items():
                        if entity in node_map:
                            node_index = node_map[entity]
                            if dataset_name != 'US_Cables_Clean_City_Ind':
                                if 'To' in directions:
                                    R[i, node_index] = 2
                                else:
                                    R[i, node_index] = 1
                            else:
                                R[i, node_index] = 1
                print(f"Number of edges in the hypergraph: {len(H.edges)}")
                print(f"Number of nodes in the hypergraph: {len(H.nodes)}")
                print('Shape of R:', R.shape)
                print('Shape of W:', W.shape)

                return [H], R, W, edge_role_mapping, node_map, edge_ID_mapping
            else:
                print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
                return [H], None, W, edge_role_mapping, node_map, edge_ID_mapping
            
    elif dataset_name == 'email-enron':

        # File paths
        nverts_file = os.path.join(path_folder, "email-Enron-full-nverts.txt")
        simplices_file = os.path.join(path_folder, "email-Enron-full-simplices.txt")

        # Load data
        with open(nverts_file, 'r') as f:
            nverts = [int(line.strip()) for line in f]
        with open(simplices_file, 'r') as f:
            simplices_raw = [int(line.strip()) for line in f]

        assert sum(nverts) == len(simplices_raw), "Mismatch in node counts"

        unique_simplices = {}
        edge_role_mapping = {}

        idx = 0
        for size in nverts:
            nodes = simplices_raw[idx:idx + size]
            idx += size

            if size < 2:
                continue  # skip malformed simplices


            simplex_key = frozenset(nodes)

            if simplex_key not in unique_simplices:
                unique_simplices[simplex_key] = nodes  # preserve order for role assignment
                sender = nodes[0]
                receivers = nodes[1:]
                roles = {sender: ['From']}
                for r in receivers:
                    roles[r] = ['To']
                edge_role_mapping[simplex_key] = roles

        # Build hypergraph from unique simplices
        H = xgi.Hypergraph()
        for node_list in unique_simplices.values():
            H.add_edge(node_list)

        node_map = {node: i for i, node in enumerate(H.nodes)}

        print(f"Hypergraph created with {len(H.edges)} unique hyperedges and {len(H.nodes)} nodes.")
        return [H], None, None, edge_role_mapping, node_map, None
    
    elif dataset_name == 'email-enron-core':
        nverts_file = os.path.join(path_folder, "email-Enron-full-nverts.txt")
        simplices_file = os.path.join(path_folder, "email-Enron-full-simplices.txt")

        # Load simplex sizes
        with open(nverts_file, 'r') as f:
            nverts = [int(line.strip()) for line in f]

        # Load flattened node list
        with open(simplices_file, 'r') as f:
            flat_nodes = [int(line.strip()) for line in f]

        assert sum(nverts) == len(flat_nodes), "Mismatch between simplex sizes and node list length"

        edge_list = []
        cables_with_entities = []
        ptr = 0

        for size in nverts:
            nodes = flat_nodes[ptr:ptr + size]
            ptr += size

            if len(nodes) < 2:
                continue  # Skip malformed hyperedges

            sender = nodes[0]
            receivers = nodes[1:]

            edge_list.append(nodes)

            # Assign roles
            entity_roles = {sender: ['From']}
            for r in receivers:
                entity_roles[r] = ['To']
            cables_with_entities.append(entity_roles)

        # Create the hypergraph
        H = xgi.Hypergraph()
        H.add_edges_from(edge_list)

        print(f"Loaded simplicial hypergraph with {len(edge_list)} hyperedges.")
        print(f"Number of nodes: {len(H.nodes)}")

        # Prepare W and R
        m = len(edge_list)
        n = len(H.nodes)
        node_map = {node: i for i, node in enumerate(H.nodes)}

        if cfg.networks.EDVW_params.W_type == 'uniform':
            W = np.ones((n, m))
        else:
            W = np.zeros((n, m))

        if cfg.networks.EDVW_params.EDVW:
            R = np.zeros((m, n))
            edge_role_mapping = {}

            for i, entity_roles in enumerate(cables_with_entities):
                key = frozenset(entity_roles.keys())
                edge_role_mapping[key] = entity_roles
                for node, roles in entity_roles.items():
                    idx = node_map.get(node)
                    if idx is not None:
                        R[i, idx] = 1 if 'From' in roles else 2

            return [H], R, W, edge_role_mapping, node_map, None
        else:
            return [H], None, W, None, node_map, None

    elif dataset_name == 'co-authors-mag':
        nverts_file = os.path.join(path_folder, "coauth-MAG-Geology-full-nverts.txt")
        simplices_file = os.path.join(path_folder, "coauth-MAG-Geology-full-simplices.txt")

        # Load simplex sizes
        with open(nverts_file, 'r') as f:
            nverts = [int(line.strip()) for line in f]

        # Load flattened node list
        with open(simplices_file, 'r') as f:
            flat_nodes = [int(line.strip()) for line in f]

        assert sum(nverts) == len(flat_nodes), "Mismatch between simplex sizes and node list length"

        edge_list = []
        cables_with_entities = []
        ptr = 0

        for size in nverts:
            nodes = flat_nodes[ptr:ptr + size]
            ptr += size

            if len(nodes) < 2:
                continue  # Skip malformed hyperedges

            sender = nodes[0]
            receivers = nodes[1:]

            edge_list.append(nodes)

            # Assign roles
            entity_roles = {sender: ['Main']}
            for r in receivers:
                entity_roles[r] = ['Secondary']
            cables_with_entities.append(entity_roles)

        # Create the hypergraph
        H = xgi.Hypergraph()
        H.add_edges_from(edge_list)

        print(f"Loaded simplicial hypergraph with {len(edge_list)} hyperedges.")
        print(f"Number of nodes: {len(H.nodes)}")

        # Prepare W and R
        m = len(edge_list)
        n = len(H.nodes)
        node_map = {node: i for i, node in enumerate(H.nodes)}


        if cfg.networks.EDVW_params.EDVW:
            edge_role_mapping = {}

            for i, entity_roles in enumerate(cables_with_entities):
                key = frozenset(entity_roles.keys())
                edge_role_mapping[key] = entity_roles

        return [H], None, None, edge_role_mapping, node_map, None

    elif 'contact-high-school' in dataset_name:

        node_labels_file = os.path.join(path_folder, f"node-labels-{dataset_name}.txt")
        label_names_file = os.path.join(path_folder, f"label-names-{dataset_name}.txt")
        hyperedges_file = os.path.join(path_folder, f"hyperedges-{dataset_name}.txt")

        # 1. Load node_id -> label index
        node_labels = {}
        with open(node_labels_file, 'r') as f:
            for i, line in enumerate(f, start=1):
                try:
                    node_labels[i] = int(line.strip())
                except ValueError:
                    continue

        # 2. Load label index -> label name
        labels_names = {}
        with open(label_names_file, 'r') as f:
            for i, line in enumerate(f, start=1):
                labels_names[i] = line.strip()

        # --- PRE-CALCULATE WEIGHTS (Unit Scaling) ---
        # Calculate weights based on the total population in node_labels
        all_labels = list(node_labels.values())
        label_counts = Counter(all_labels)
        num_classes = len(label_counts)

        # Formula: Weight = 1 / (Number_of_Classes * Count_of_Specific_Class)
        # This ensures the sum of weights for Class A == sum of weights for Class B
        label_weights = {}
        for label, count in label_counts.items():
            if count > 0:
                label_weights[label] = 1.0 / (num_classes * count)
            else:
                label_weights[label] = 0.0
        
        print(f"Class Weights Calculated: {label_weights}")
        # --------------------------------------------

        edge_set = set()
        edge_list = []
        cables_with_entities = []

        with open(hyperedges_file, 'r') as f:
            for line in f:
                nodes = [int(x.strip()) for x in line.strip().split(',')]
                
                if len(nodes) < 2:
                    continue 

                edge_key = frozenset(nodes)
                if edge_key in edge_set:
                    continue 

                edge_set.add(edge_key)
                edge_list.append(nodes)

                # Assign roles AND weights based on node labels
                entity_roles = {}
                for node in nodes:
                    label_idx = node_labels.get(node, -1)
                    
                    # Retrieve the pre-calculated weight for this class
                    # Default to 0 if label is missing
                    weight = label_weights.get(label_idx, 0.0)
                    
                    # Store both label and weight in the list
                    # Structure: [label_index, normalized_weight]
                    entity_roles[node] = [label_idx, weight]
                    
                cables_with_entities.append(entity_roles)

        # Create hypergraph
        H = xgi.Hypergraph()
        H.add_edges_from(edge_list)

        node_map = {node: i for i, node in enumerate(H.nodes)}
        
        # Note: edge_roles_final keys are frozensets of nodes, values are the entity_roles dicts
        edge_roles_final = {
            frozenset(entity_roles.keys()): entity_roles
            for entity_roles in cables_with_entities
        }

        print(f"Loaded unique hypergraph with {len(edge_list)} hyperedges.")
        print(f"Number of nodes: {len(H.nodes)}")

        return [H], None, None, edge_roles_final, node_map, None
    
    elif dataset_name == 'email-eu':
        nverts_file = os.path.join(path_folder, "email-Eu-full-nverts.txt")
        simplices_file = os.path.join(path_folder, "email-Eu-full-simplices.txt")

        # Load simplex sizes
        with open(nverts_file, 'r') as f:
            nverts = [int(line.strip()) for line in f]

        # Load flattened node list
        with open(simplices_file, 'r') as f:
            flat_nodes = [int(line.strip()) for line in f]

        assert sum(nverts) == len(flat_nodes), "Mismatch between simplex sizes and node list length"

        edge_set = set()
        edge_list = []
        cables_with_entities = []

        ptr = 0
        for size in nverts:
            nodes = flat_nodes[ptr:ptr + size]
            ptr += size

            if len(nodes) < 2:
                continue  # skip malformed


            sender = nodes[0]
            receivers = nodes[1:]
            all_entities = [sender] + receivers
            # Define uniqueness based on all entities (no distinction on the directionality of edges)
            sender_receiver_key = frozenset(all_entities)
            if sender_receiver_key in edge_set:
                continue  # already added
            edge_set.add(sender_receiver_key)
            edge_list.append(all_entities)

            # Assign roles
            entity_roles = {sender: ['From']}
            for r in receivers:
                entity_roles[r] = ['To']
            cables_with_entities.append(entity_roles)

        # Create the hypergraph
        H = xgi.Hypergraph()
        # Convert each edge to a tuple to make it hashable (preserving order), then use a set
        unique_sequences = set(tuple(edge) for edge in edge_list)

        # Count of unique sequences
        print(f"Number of unique sequences: {len(unique_sequences)}")
        print('edge list length:', len(edge_list))
        print('edge set length:', len(edge_set))  
        H.add_edges_from(edge_list)

        print(f"Loaded unique simplicial hypergraph with {len(edge_list)} hyperedges.")
        print(f"Number of nodes: {len(H.nodes)}")

        m = len(edge_list)
        n = len(H.nodes)
        node_map = {node: i for i, node in enumerate(H.nodes)}

        edge_role_mapping = {}
        if cfg.networks.EDVW_params.EDVW:
            for i, entity_roles in enumerate(cables_with_entities):
                key = frozenset(entity_roles.keys())
                edge_role_mapping[key] = entity_roles

        return [H], None, None, edge_role_mapping, node_map, None


    elif dataset_name == 'email-enron':
            nverts_file = os.path.join(path_folder, "email-Enron-full-nverts.txt")
            simplices_file = os.path.join(path_folder, "email-Enron-full-simplices.txt")
            # Load simplex sizes
            with open(nverts_file, 'r') as f:
                nverts = [int(line.strip()) for line in f]

            # Load flattened node list
            with open(simplices_file, 'r') as f:
                flat_nodes = [int(line.strip()) for line in f]

            assert sum(nverts) == len(flat_nodes), "Mismatch between simplex sizes and node list length"

            edge_list = []
            cables_with_entities = []
            ptr = 0
            for size in nverts:
                nodes = flat_nodes[ptr:ptr + size]
                ptr += size

                if len(nodes) < 2:
                    continue  # skip malformed

                sender = nodes[0]
                receivers = nodes[1:]
                all_entities = [sender] + receivers

                # Define uniqueness based on sender + set of receivers
                sender_receiver_key = frozenset(all_entities)
                if sender_receiver_key in edge_set:
                    continue  # already added
                edge_set.add(sender_receiver_key)

                edge_list.append(all_entities)

                # Assign roles
                entity_roles = {sender: ['From']}
                for r in receivers:
                    entity_roles[r] = ['To']
                cables_with_entities.append(entity_roles)

            # Create the hypergraph
            H = xgi.Hypergraph()
            H.add_edges_from(edge_list)

            print(f"Loaded simplicial hypergraph with {len(edge_list)} hyperedges.")
            print(f"Number of nodes: {len(H.nodes)}")

            # Prepare W and R
            m = len(edge_list)
            n = len(H.nodes)
            node_map = {node: i for i, node in enumerate(H.nodes)}


            if cfg.networks.EDVW_params.EDVW:
                edge_role_mapping = {}

                for i, entity_roles in enumerate(cables_with_entities):
                    key = frozenset(entity_roles.keys())
                    edge_role_mapping[key] = entity_roles

            return [H], None, None, edge_role_mapping, node_map, None

    elif dataset_name == 'coauth-DBLP':
        nverts_file = os.path.join(path_folder, "coauth-DBLP-nverts.txt")
        simplices_file = os.path.join(path_folder, "coauth-DBLP-simplices.txt")
        node_dict_file = os.path.join(path_folder, "coauth-DBLP-node-labels.txt")
        # Load simplex sizes
        with open(nverts_file, 'r') as f:
            nverts = [int(line.strip()) for line in f]

        node_labels = {}
        with open(node_dict_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                node_id_str, label = line.split(' ', 1)  # split only at the first space
                node_labels[int(node_id_str)] = label.strip()
        # Load flattened node list
        with open(simplices_file, 'r') as f:
            flat_nodes = [int(line.strip()) for line in f]

        assert sum(nverts) == len(flat_nodes), "Mismatch between simplex sizes and node list length"

        edge_list = []
        cables_with_entities = []
        ptr = 0

        for size in nverts:
            nodes = flat_nodes[ptr:ptr + size]
            ptr += size

            if len(nodes) < 2:
                continue  # Skip malformed hyperedges

            sender = node_labels[nodes[0]]
            receivers = [node_labels[idx] for idx in nodes[1:]]

            edge_list.append(nodes)
            # Assign roles
            entity_roles = {sender: ['From']}
            for r in receivers:
                entity_roles[r] = ['To']
            cables_with_entities.append(entity_roles)

        # Create the hypergraph
        H = xgi.Hypergraph()
        H.add_edges_from(edge_list)

        print(f"Loaded simplicial hypergraph with {len(edge_list)} hyperedges.")
        print(f"Number of nodes: {len(H.nodes)}")

        # Create node index mapping
        node_map = {node: i for i, node in enumerate(H.nodes)}

        # Prepare edge-role mapping if needed
        if cfg.networks.EDVW_params.EDVW:
            edge_role_mapping = {
                frozenset(entity_roles.keys()): entity_roles
                for entity_roles in cables_with_entities
            }
        else:
            edge_role_mapping = None

        return [H], None, None, edge_role_mapping, node_map, None

    elif dataset_name in ['senate-bills', 'senate-committees']: 
        node_labels_file = os.path.join(path_folder, f"node-labels-{dataset_name}.txt")
        label_names_file = os.path.join(path_folder, f"label-names-{dataset_name}.txt")
        hyperedges_file = os.path.join(path_folder, f"hyperedges-{dataset_name}.txt")

        # Load node_id -> label index
        node_labels = {}
        with open(node_labels_file, 'r') as f:
            for i, line in enumerate(f, start=1):
                node_labels[i] = int(line.strip())

        # Load label index -> label name
        labels_names = {}
        with open(label_names_file, 'r') as f:
            for i, line in enumerate(f, start=1):
                labels_names[i] = line.strip()

        edge_set = set()
        edge_list = []
        cables_with_entities = []

        with open(hyperedges_file, 'r') as f:
            for line in f:
                nodes = [int(x.strip()) for x in line.strip().split(',')]
                if len(nodes) < 2:
                    continue  # skip malformed
                """
                if len(nodes) < 3:
                    continue  # skip hyperedges with less than 3 nodes
                """
                edge_key = frozenset(nodes)
                if edge_key in edge_set:
                    continue  # skip duplicate

                edge_set.add(edge_key)
                edge_list.append(nodes)

                # Assign roles based on node labels
                entity_roles = {}
                for node in nodes:
                    label_idx = node_labels.get(node, -1)
                    role = labels_names.get(label_idx, "Unknown")
                    entity_roles[node] = [role]
                cables_with_entities.append(entity_roles)

        # Create hypergraph
        H = xgi.Hypergraph()
        H.add_edges_from(edge_list)

        node_map = {node: i for i, node in enumerate(H.nodes)}

        edge_roles_final = {
            frozenset(entity_roles.keys()): entity_roles
            for entity_roles in cables_with_entities
        }

        print(f"Loaded unique hypergraph with {len(edge_list)} hyperedges.")
        print(f"Number of nodes: {len(H.nodes)}")

        return [H], None, None, edge_roles_final, node_map, None

    elif 'synthetic_watts_strogatz_hypergraph_fixed' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        d = cfg["networks"][dataset_name]["d"] # Edge size
        density = cfg["networks"][dataset_name]["density"] # density 
        k = int(density * n)
        l = cfg["networks"][dataset_name]["l"] # Overlap between edges
        p_min = cfg["networks"][dataset_name]["p_min"] # The rewiring probability
        p_max = cfg["networks"][dataset_name]["p_max"] # The rewiring probability
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        plist = np.logspace(np.log10(p_min), np.log10(p_max), num=nb_p_values)
        print('plist', plist)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for p in plist]

        return Hlist, None, None, None, None, None
    
    
    
    elif 'synthetic_watts_strogatz_hypergraph_probability' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        d = cfg["networks"][dataset_name]["d"] # Edge size
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        l = cfg["networks"][dataset_name]["l"] # Overlap between edges
        p_min = cfg["networks"][dataset_name]["p_min"] # The rewiring probability
        p_max = cfg["networks"][dataset_name]["p_max"] # The rewiring probability
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        plist = np.logspace(np.log10(p_min), np.log10(p_max), num=nb_p_values)
        print('plist', plist)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for p in plist]

        return Hlist, None, None, None, None, None

    elif 'synthetic_heterogeneous_watts_strogatz_hypergraph' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]        
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        l = cfg["networks"][dataset_name]["l"]# Overlap between edges
        p_min = cfg["networks"][dataset_name]["p_min"] # The rewiring probability
        p_max = cfg["networks"][dataset_name]["p_max"] # The rewiring probability
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        plist = np.logspace(np.log10(p_min), np.log10(p_max), num=nb_p_values)
        orders_list = np.arange(min_order,max_order+1,step=order_step)
        print('order list',orders_list)
        print('plist', plist)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = []
        for p in plist:
            print('p',p)
            H_union = xgi.Hypergraph()
            for i, d in enumerate(orders_list):
                print('d',d)
                print('l',l)
                H_union.add_edges_from(xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed).edges.members())
            Hlist.append(H_union)
            orders = H_union.edges.order.aslist()
        return Hlist, None, None, None, None, None


    elif 'synthetic_heterogeneous_watts_strogatz_density_hypergraph' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]        
        klist = cfg["networks"][dataset_name]["klist"] # Number of edges of which a node is a part. Should be a multiple of 2.
        lratio = cfg["networks"][dataset_name]["lratio"]# Overlap between edges
        p = cfg["networks"][dataset_name]["p"] # The rewiring probability
        nb_k_values = cfg["networks"][dataset_name]["nb_k_values"]
        orders_list = np.arange(min_order,max_order+1,step=order_step)
        klist = np.arange(klist[0], klist[1]+1, step=(klist[1]-klist[0])//(nb_k_values-1))
        print('order list',orders_list)
        print('k_list', klist)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = []
        for k in klist:
            H_union = xgi.Hypergraph()
            for i, d in enumerate(orders_list):
                if isinstance(lratio, (float, int)):
                    l = int(d / lratio)
                else:
                    l = lratio[i]
                H_union.add_edges_from(xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed).edges.members())
            Hlist.append(H_union)
        return Hlist, None, None, None, None, None
    
    elif 'synthetic_heterogeneous_watts_strogatz_degree_hypergraph' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]        
        kmin = cfg["networks"][dataset_name]["kmin"] # Number of edges of which a node is a part. Should be a multiple of 2.
        kmax = cfg["networks"][dataset_name]["kmax"] # Number of edges of which a node is a part. Should be a multiple of 2.
        lratio = cfg["networks"][dataset_name]["lratio"] # Overlap between edges
        p = cfg["networks"][dataset_name]["p"] # The rewiring probability
        nb_k_values = cfg["networks"][dataset_name]["nb_k_values"]
        klist = np.arange(kmin, kmax, step=(kmax-kmin)//(nb_k_values-1))
        orders_list = np.arange(min_order,max_order+1,step=order_step)
        print('order list',orders_list)
        print('klist', klist)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = []
        for k in klist:
            print('k',k)
            H_union = xgi.Hypergraph()
            for d in orders_list:
                l = int(d / lratio)
                H_union.add_edges_from(xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed).edges.members())
            Hlist.append(H_union)
            orders = H_union.edges.order.aslist()
        print('Hlist length', len(Hlist))
        return Hlist, None, None, None, None, None
    
    elif 'synthetic_heterogeneous_watts_strogatz_overlap_hypergraph' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]        
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        lratio_min = cfg["networks"][dataset_name]["lratio_min"] # Overlap between edges
        lratio_max = cfg["networks"][dataset_name]["lratio_max"] # Overlap between edges

        p = cfg["networks"][dataset_name]["p"] # The rewiring probability

        nb_l_values = cfg["networks"][dataset_name]["nb_l_values"]
        lratio_list = np.linspace(lratio_min,lratio_max,num=nb_l_values)
        orders_list = np.arange(min_order,max_order+1,step=order_step)
        print('order list',orders_list)
        print('lratio_list', lratio_list)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = []
        for lratio in lratio_list:
            print('p',p)
            H_union = xgi.Hypergraph()
            for d in orders_list:
                l = int(d / lratio)
                H_union.add_edges_from(xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed).edges.members())
            Hlist.append(H_union)
            orders = H_union.edges.order.aslist()
        print('Hlist length', len(Hlist))
        return Hlist, None, None, None, None, None
    

    
    elif 'synthetic_watts_strogatz_hypergraph_node' in dataset_name:
        nrange = cfg["networks"][dataset_name]["n"]
        node_step = cfg["networks"][dataset_name]["node_step"]
        d = cfg["networks"][dataset_name]["d"]
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        l = cfg["networks"][dataset_name]["l"] # Overlap between edges
        p = cfg["networks"][dataset_name]["p"] # The rewiring probability
        nlist = np.arange(nrange[0],nrange[1]+1,step=node_step)
        seed = cfg["networks"][dataset_name]["seed"]

        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for n in nlist]
        return Hlist, None, None, None, None, None
    
    elif 'synthetic_watts_strogatz_hypergraph_degree' in dataset_name:
        n = cfg["networks"][dataset_name]["n"]
        d = cfg["networks"][dataset_name]["d"]
        krange = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        kstep = cfg['networks'][dataset_name]["kstep"]
        l = cfg["networks"][dataset_name]["l"] # Overlap between edges
        p = cfg["networks"][dataset_name]["p"] # The rewiring probability
        klist = np.arange(krange[0],krange[1]+1,step=kstep)
        print('klist',klist)
        seed = cfg["networks"][dataset_name]["seed"]

        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for k in klist]
        return Hlist, None, None, None, None, None

    elif 'synthetic_watts_strogatz_hypergraph_size' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        drange = cfg["networks"][dataset_name]["d"] # Edge size
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        l = cfg["networks"][dataset_name]["l"] # Overlap between edges
        p = cfg["networks"][dataset_name]["p"] # The rewiring probability
        dstep = cfg["networks"][dataset_name]["dstep"]
        dlist = np.arange(drange[0],drange[1]+1,step=dstep)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for d in dlist]
        print('dlist',dlist)
        return Hlist, None, None, None, None, None

    elif 'synthetic_watts_strogatz_hypergraph_overlap' in dataset_name: 
        n = cfg["networks"][dataset_name]["n"]
        d = cfg["networks"][dataset_name]["d"] # Edge size
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        lrange = cfg["networks"][dataset_name]["l"] # Overlap between edges
        p = cfg["networks"][dataset_name]["p"] # The rewiring probability
        nb_l_values = cfg["networks"][dataset_name]["nb_l_values"]
        llist = np.linspace(lrange[0],lrange[1],num=nb_l_values).astype(int)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for l in llist]

        return Hlist, None, None, None, None, None


    elif 'synthetic_random_hypergraph_probability' in dataset_name:
        
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]
        pmin = cfg["networks"][dataset_name]["pmin"]
        pmax = cfg["networks"][dataset_name]["pmax"]
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        seed = cfg["networks"][dataset_name]["seed"]
        max_comb = cfg["networks"][dataset_name]["max_comb"]
        plist = np.logspace(np.log10(pmin), np.log10(pmax), num=nb_p_values)
        orders_list = np.arange(min_order,max_order,step=order_step)
        Hlist = [fast_random_hypergraph(n=n,order=orders_list,ps=[p]*len(orders_list), seed=seed, max_comb=max_comb ) for p in plist]


        print('plist', plist)
        ## Check validity of hypergraphs 
        for idx, p in enumerate(plist):
            H = Hlist[idx]
            if p < 1/np.sqrt(H.num_nodes*H.num_edges):
               print('number of components:', len(list(xgi.connected_components(H))))
               Warning(f"Generated hypergraph at p={p} for graph {idx} with {H.num_nodes} nodes and {H.num_edges} edges may be disconnected. Consider increasing p or n.")

        return Hlist, None, None, None, None, None
    
    elif 'synthetic_random_hypergraph_linear_PA' in dataset_name:
        
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]
        seed = cfg["networks"][dataset_name]["seed"]
        max_comb = cfg["networks"][dataset_name]["max_comb"]
        orders_list = np.arange(min_order,max_order,step=order_step)
        plist = [order for order in orders_list]/ (np.sum(orders_list))
        Hlist = [fast_random_hypergraph(n=n,order=orders_list,ps=plist, seed=seed, max_comb=max_comb )]

        for H in Hlist:
            if len(list(xgi.connected_components(H))) > 1: 
                   ValueError('More than one component')
        return Hlist, None, None, None, None, None
    
    elif 'synthetic_random_hypergraph_custom_jaccard' in dataset_name:

        # --- Load Config ---
        c = cfg["networks"][dataset_name]
        n = c["n"]
        min_order = c["min_order"]
        max_order = c["max_order"]
        order_step = c["order_step"]
        seed = c["seed"]
        max_comb = c["max_comb"]
        
        # Ranges for Random Search
        pmin = c["pmin"]
        pmax = c["pmax"]
        
        # How many random combinations to try?
        # Use nb_p_values to control the number of trials
        n_trials = c["nb_p_values"] 
        target_jaccard = c["jaccard_range"] # e.g. [0.0, 0.5]

        # ---------------------------------------------------------
        # 1. HELPER: Fast Jaccard Estimation (Robust)
        # ---------------------------------------------------------
        def estimate_jaccard_stats(H, n_samples=200):
            """Returns (min, mean, max) Jaccard index estimated from random pairs."""
            if H.num_edges == 0: return 0.0, 0.0, 0.0

            # --- FIX: Use H.nodes directly to handle non-contiguous IDs ---
            adj = {n: set() for n in H.nodes} 
            
            # Build adjacency (sets of neighbors)
            for edge in H.edges.members():
                edge_members = list(edge)
                for node in edge_members:
                    if node in adj:
                        adj[node].update(edge_members)
            
            scores = []
            
            # Sample random edges
            all_edges = list(H.edges.members())
            n_to_sample = min(len(all_edges), n_samples)
            sampled_edges = random.sample(all_edges, n_to_sample)
            
            for edge in sampled_edges:
                edge = list(edge)
                if len(edge) < 2: continue
                
                # Pick 2 random nodes (simulating overlap check)
                try:
                    u, v = random.sample(edge, 2)
                except ValueError:
                    continue 
                
                if u not in adj or v not in adj: continue

                nu = adj[u]
                nv = adj[v]
                
                intersection = len(nu.intersection(nv))
                union = len(nu.union(nv))
                
                if union > 0:
                    scores.append(intersection / union)
                else:
                    scores.append(0.0)
            
            if not scores: return 0.0, 0.0, 0.0
            return np.min(scores), np.mean(scores), np.max(scores)

        # ---------------------------------------------------------
        # 2. OPTIMIZER: Random Search for Best 'ps' Vector
        # ---------------------------------------------------------
        print(f"--- Optimizing {dataset_name} ---")
        print(f"Goal: Jaccard Range {target_jaccard}")
        print(f"Strategy: Random Search ({n_trials} trials)")
        print(f"Constraint: p in [{pmin}, {pmax}] for each order independently")
        
        orders_list = np.arange(min_order, max_order + 1, step=order_step)
        
        best_H = None
        best_score = float('inf')
        best_ps = []
        best_stats = (0,0,0)

        # Use fixed seed for reproducibility of the SEARCH itself
        rng = np.random.default_rng(seed)

        for trial_i in tqdm(range(n_trials), desc="Searching Combinations"):
            
            # --- GENERATE RANDOM PS VECTOR ---
            # For each order, pick a p independently between pmin and pmax.
            # We use Log-Uniform sampling because probabilities vary by orders of magnitude.
            # If pmin=0.001 and pmax=0.1, we want to explore 0.001, 0.01, 0.1 equally.
            
            exponent_min = np.log10(pmin)
            exponent_max = np.log10(pmax)
            
            random_exponents = rng.uniform(exponent_min, exponent_max, size=len(orders_list))
            ps_candidate = 10 ** random_exponents
            
            # Convert numpy array to list for generator
            ps_candidate = ps_candidate.tolist()
            
            # Explicit Sanity Check: Ensure no p causes crashes
            ps_clean = []
            for p in ps_candidate:
                if p < 1e-15: p = 0.0
                if p > 1.0: p = 1.0
                ps_clean.append(p)

            # --- GENERATE GRAPH ---
            # We use the clean ps list
            H_curr = fast_random_hypergraph(
                n=n, 
                order=orders_list, 
                ps=ps_clean, 
                seed=seed + trial_i, # Vary seed for graph generation each time
                max_comb=max_comb, 
                show_progress=False
            )

            if H_curr.num_edges == 0: continue

            # --- EVALUATE ---
            j_min, j_mean, j_max = estimate_jaccard_stats(H_curr)
            
            # Score: Distance from target range [t_min, t_max]
            t_min, t_max = target_jaccard
            
            # 1. Coverage Error: Are we covering the boundaries?
            # We want j_min <= t_min (so we cover the low end)
            # We want j_max >= t_max (so we cover the high end)
            err_min = max(0, j_min - t_min) 
            err_max = max(0, t_max - j_max) 
            
            # 2. Centering Error: Is the mean somewhat in the middle?
            # This prevents finding a graph that is just a flat line at 0.0 or 0.5
            center = (t_min + t_max) / 2
            err_mean = abs(j_mean - center)
            
            # Total Error (Weighted)
            total_err = err_min + err_max + (err_mean * 0.2)

            if total_err < best_score:
                best_score = total_err
                best_H = H_curr
                best_ps = ps_clean
                best_stats = (j_min, j_mean, j_max)
                
                # Early stopping if perfect
                if err_min < 0.01 and err_max < 0.01:
                    print(f"Found perfect match at trial {trial_i}!")
                    break

        print("\n=== OPTIMIZATION RESULTS ===")
        print(f"Best Error: {best_score:.4f}")
        print(f"Jaccard Stats: Min={best_stats[0]:.3f}, Mean={best_stats[1]:.3f}, Max={best_stats[2]:.3f}")
        print("Best Probability Vector (ps):")
        print([f"{p:.5f}" for p in best_ps])

        # Return format
        Hlist = [best_H]
        return Hlist, None, None, None, None, None

    elif 'synthetic_random_hypergraph_custom_jaccard_decay' in dataset_name:
        import random
        from math import comb, log, floor
        from tqdm import tqdm
        import xgi

        # --- Load Config ---
        c = cfg["networks"][dataset_name]
        n = c["n"]
        min_order = c["min_order"]
        max_order = c["max_order"]
        order_step = c["order_step"]
        seed = c["seed"]
        max_comb = c["max_comb"]
        
        # Search ranges
        pmin = c["pmin"]
        pmax = c["pmax"]
        nb_p_values = c["nb_p_values"]
        target_jaccard = c["jaccard_range"] # e.g. [0.0, 0.5]

 # ---------------------------------------------------------
        # 1. HELPER: Fast Jaccard Estimation (Clique Projection)
        # ---------------------------------------------------------
        def estimate_jaccard_stats(H, n_samples=200):
            """Returns (min, mean, max) Jaccard index estimated from random pairs."""
            if H.num_edges == 0: return 0.0, 0.0, 0.0

            # --- FIX: Use H.nodes directly to handle non-contiguous IDs ---
            adj = {n: set() for n in H.nodes} 
            
            # Build adjacency (sets of neighbors)
            for edge in H.edges.members():
                # XGI edges can be frozen sets; convert to list for iteration
                edge_members = list(edge)
                for node in edge_members:
                    # Update neighbors for 'node' with all other nodes in this edge
                    if node in adj:
                        adj[node].update(edge_members)
            
            scores = []
            
            # Sample random edges to simulate "missing/preserved" split logic
            all_edges = list(H.edges.members())
            # Safety check if graph has fewer edges than n_samples
            n_to_sample = min(len(all_edges), n_samples)
            sampled_edges = random.sample(all_edges, n_to_sample)
            
            for edge in sampled_edges:
                edge = list(edge)
                if len(edge) < 2: continue
                
                # Pick 2 random nodes from this edge (simulating overlap check)
                try:
                    u, v = random.sample(edge, 2)
                except ValueError:
                    continue # Should not happen with len check, but safe
                
                # Verify nodes exist in GCC (sanity check)
                if u not in adj or v not in adj:
                    continue

                nu = adj[u]
                nv = adj[v]
                
                intersection = len(nu.intersection(nv))
                union = len(nu.union(nv))
                
                if union > 0:
                    scores.append(intersection / union)
                else:
                    scores.append(0.0)
            
            if not scores: return 0.0, 0.0, 0.0
            return np.min(scores), np.mean(scores), np.max(scores)

        # ---------------------------------------------------------
        # 2. OPTIMIZER: Find Best Probability Curve
        # ---------------------------------------------------------
        print(f"--- Optimizing {dataset_name} for Jaccard Range {target_jaccard} ---")
        
        # Search Space
        # 1. Base Probability (for order 2): Logspace from pmin to pmax
        base_probs = np.logspace(np.log10(pmin), np.log10(pmax), num=nb_p_values)
        
        # 2. Structure Factors (Decay): How much p drops as order increases
        # 0.0 = Uniform (Your old way), 3.0 = Strong decay (Structure)
        decay_factors = [1.5, 2.0, 2.5, 3.0] 
        
        orders_list = np.arange(min_order, max_order + 1, step=order_step)
        
        best_H = None
        best_score = float('inf')
        best_params = {}

        # Grid Search Loop
        for decay in tqdm(decay_factors, desc="Structure Search"):
            for base_p in base_probs:
                
                # --- Construct 'ps' List ---
                # We calculate a specific probability for each order in 'orders_list'
                ps_candidate = []
                for d in orders_list:
                    k = d + 1
                    
                    # Logic: Probability decreases as order increases to prevent clique explosion
                    # Formula: p_k = p_base * (min_k / k)^decay
                    scaling_factor = ((min_order + 1) / k) ** decay
                    
                    # Target probability
                    raw_p = base_p * scaling_factor
                    
                    # IMPORTANT: Normalize by Combinations C(n,k)?
                    # If we don't, large edges become statistically impossible or explode.
                    # A standard approach for random hypergraphs is to keep expected DEGREE constant.
                    # To do that, we usually need p to drop significantly.
                    # The formula above handles the "physics", now we just clamp it.
                    
                    # Sanitize p to avoid ZeroDivision in your generator
                    if raw_p < 1e-15: 
                        p = 0.0
                    else:
                        p = min(1.0, raw_p)
                    
                    ps_candidate.append(p)

                # --- Generate ---
                # We use your generator exactly as defined
                H_curr = fast_random_hypergraph(
                    n=n, 
                    order=orders_list, 
                    ps=ps_candidate, 
                    seed=seed, 
                    max_comb=max_comb, 
                    show_progress=False
                )

                if H_curr.num_edges == 0: continue

                # --- Evaluate ---
                j_min, j_mean, j_max = estimate_jaccard_stats(H_curr)
                
                # Score: Distance from target range [target_min, target_max]
                t_min, t_max = target_jaccard
                
                # We penalize if the max observed jaccard is LOWER than target max
                # We penalize if the min observed jaccard is HIGHER than target min
                # We want the distribution to STRETCH across the range.
                
                err_min = max(0, j_min - t_min) # We want j_min <= t_min
                err_max = max(0, t_max - j_max) # We want j_max >= t_max
                
                # Bonus: Penalize if mean is too far from center
                center = (t_min + t_max) / 2
                err_mean = abs(j_mean - center)
                
                total_err = err_min + err_max + (err_mean * 0.5)

                if total_err < best_score:
                    best_score = total_err
                    best_H = H_curr
                    best_params = {'base_p': base_p, 'decay': decay, 'stats': (j_min, j_mean, j_max)}

        print(f"Optimal Parameters Found: Base P={best_params['base_p']:.4f}, Decay={best_params['decay']}")
        print(f"Resulting Jaccard Stats: Min={best_params['stats'][0]:.3f}, Mean={best_params['stats'][1]:.3f}, Max={best_params['stats'][2]:.3f}")

        # Return format expected by your pipeline
        # Hlist is a list of 1 graph (the best one)
        Hlist = [best_H]
        
        return Hlist, None, None, None, None, None

    elif 'synthetic_random_hypergraph_decay_probability' in dataset_name: 
        from math import comb

        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]
        
        # We treat these as "Target Average Degree" (k) for the smallest order
        k_min = cfg["networks"][dataset_name]["pmin"]
        k_max = cfg["networks"][dataset_name]["pmax"]
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        
        seed = cfg["networks"][dataset_name]["seed"]
        max_comb = cfg["networks"][dataset_name]["max_comb"]
        decay_rate = cfg["networks"][dataset_name]["decay_rate"]
        # Generate range of Target Degrees (Density)
        target_k_list = np.linspace(k_min, k_max, num=nb_p_values)
        orders_list = np.arange(min_order, max_order + 1, step=order_step)
        
        Hlist = []
        
        print(f"Generating {nb_p_values} hypergraphs with decay rate {decay_rate}...")

        for target_avg_degree in tqdm(target_k_list, desc="Generating Hypergraphs"):
            # Calculate dynamic probabilities 'ps' for this specific density
            ps_dynamic = []
            
            # 1. Calculate how many edges we want for the SMALLEST order (the backbone)
            m_base = (n * target_avg_degree) / (min_order + 1)
            
            for d in orders_list:
                k_size = int(d + 1)
                
                # 2. Decay the Target Edge Count (M) for larger orders
                # Power Law: M_k = M_base * (min_order / d)^decay
                target_m = m_base * ((min_order / d) ** decay_rate)
                
                # 3. Convert Target M to Probability p
                # p = Target_Edges / Possible_Combinations
                total_possible = comb(n, k_size)
                
                # 4. Calculate raw probability
                if total_possible > 0:
                    raw_p = target_m / total_possible
                else:
                    raw_p = 0.0

                # 5. Sanitize p
                # If p is too small (causing log errors later), force it to 0.0
                if raw_p < 1e-15:
                    p = 0.0
                else:
                    p = min(1.0, raw_p)
                    
                ps_dynamic.append(p)

            # Generate Graph using the clean probability list
            H = fast_random_hypergraph(
                n=n, 
                order=orders_list, 
                ps=ps_dynamic, 
                seed=seed, 
                max_comb=max_comb,
                show_progress=False 
            )
            Hlist.append(H)

        ## Check validity of hypergraphs 
        for idx, H in enumerate(Hlist):
            if H.num_edges == 0:
               print(f"[Warning] Graph {idx} is empty. Increase pmin.")

        return Hlist, None, None, None, None, None

    elif 'synthetic_random_hypergraph_preferential_probability' in dataset_name:
        
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order  = cfg["networks"][dataset_name]["max_order"]
        order_step = cfg["networks"][dataset_name]["order_step"]
        pmin = cfg["networks"][dataset_name]["pmin"]
        pmax = cfg["networks"][dataset_name]["pmax"]
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        seed = cfg["networks"][dataset_name]["seed"]
        max_comb = cfg["networks"][dataset_name]["max_comb"]
        plist = np.logspace(np.log10(pmin), np.log10(pmax), num=nb_p_values)
        orders_list = np.arange(min_order,max_order,step=order_step)
        Hlist = [fast_random_hypergraph(n=n,order=orders_list,ps=[p]*len(orders_list), seed=seed, max_comb=max_comb ) for p in plist]


        print('plist', plist)
        ## Check validity of hypergraphs 
        for idx, p in enumerate(plist):
            H = Hlist[idx]
            if p < 1/np.sqrt(H.num_nodes*H.num_edges):
               print('number of components:', len(list(xgi.connected_components(H))))
               Warning(f"Generated hypergraph at p={p} for graph {idx} with {H.num_nodes} nodes and {H.num_edges} edges may be disconnected. Consider increasing p or n.")

        return Hlist, None, None, None, None, None
    
    elif 'synthetic_random_hypergraph_size' in dataset_name:
        
        n = cfg["networks"][dataset_name]["n"]
        min_order  = cfg["networks"][dataset_name]["min_order"]
        max_order_range  = cfg["networks"][dataset_name]["max_order"]
        max_order_step = cfg["networks"][dataset_name]["max_order_step"]
        order_step = cfg["networks"][dataset_name]["order_step"]
        pmin = cfg["networks"][dataset_name]["pmin"]
        pmax = cfg["networks"][dataset_name]["pmax"]
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        seed = cfg["networks"][dataset_name]["seed"]
        max_comb = cfg["networks"][dataset_name]["max_comb"]
        plist = np.logspace(np.log10(pmin), np.log10(pmax), num=nb_p_values)
        orders_list = np.arange(min_order,max_order,step=order_step)
        Hlist = [fast_random_hypergraph(n=n,order=orders_list,ps=[p]*len(orders_list), seed=seed, max_comb=max_comb ) for p in plist]
        return Hlist, None, None, None, None, None


    # --- AXIS 1: DCSBM VARYING ASSORTATIVITY ---
    elif 'synthetic_dcsbm_varying_assortativity' in dataset_name:
        import xgi
        
        n = cfg["networks"][dataset_name]["n"]
        num_groups = cfg["networks"][dataset_name]["num_communities"] 
        seed = cfg["networks"][dataset_name]["seed"]
        
        rho_range = cfg["networks"][dataset_name]["rho_range"]
        nb_rho_values = cfg["networks"][dataset_name]["nb_rho_values"]
        rholist = np.linspace(rho_range[0], rho_range[1], num=nb_rho_values)
        
        avg_degree = cfg["networks"][dataset_name]["avg_degree"] 
        avg_edge_size = cfg["networks"][dataset_name]["avg_edge_size"]
        
        rng = np.random.default_rng(seed)
        
        Hlist = []
        for rho in rholist:
            g1 = {i: i % num_groups for i in range(n)}
            total_volume = n * avg_degree
            num_edges = int(total_volume / avg_edge_size)
            g2 = {i: i % num_groups for i in range(num_edges)}
            
            # Generate target degrees/sizes
            k1_vals = rng.poisson(avg_degree, n)
            k1_vals = np.maximum(k1_vals, 1) 
            k2_vals = rng.poisson(avg_edge_size, num_edges)
            k2_vals = np.maximum(k2_vals, 2) 
            
            # Match Sums
            diff = sum(k1_vals) - sum(k2_vals)
            if diff > 0:
                indices = rng.choice(num_edges, diff, replace=True)
                for i in indices: k2_vals[i] += 1
            elif diff < 0:
                indices = rng.choice(n, abs(diff), replace=True)
                for i in indices: k1_vals[i] += 1
                
            k1 = {i: v for i, v in enumerate(k1_vals)}
            k2 = {i: v for i, v in enumerate(k2_vals)}
            
            # Build Omega
            M = sum(k1_vals)
            omega = np.zeros((num_groups, num_groups))
            base_share = M / (num_groups * num_groups)
            
            if rho >= 0:
                p_in = base_share * (1 + rho * (num_groups - 1))
                p_out = (M - (p_in * num_groups)) / (num_groups * (num_groups - 1)) if num_groups > 1 else 0
            else:
                factor = abs(rho)
                p_diag = base_share * (1 - factor)
                p_off = (M - (p_diag * num_groups)) / (num_groups * (num_groups - 1))
                p_in = p_diag
                p_out = p_off

            for i in range(num_groups):
                for j in range(num_groups):
                    omega[i, j] = p_in if i == j else p_out
            
            omega_sum = np.sum(omega)
            omega[0, 0] += (M - omega_sum)
            
            try:
                H = xgi.dcsbm_hypergraph(k1, k2, g1, g2, omega, seed=seed)
                
                # --- FIX: CLEANUP INVALID EDGES ---
                # Use len(H.edges.members(e)) instead of H.edges.size(e)
                invalid_edges = [e for e in H.edges if len(H.edges.members(e)) < 2]
                if invalid_edges:
                    H.remove_edges_from(invalid_edges)
                
                if H.num_edges == 0:
                    print(f"Warning: Graph collapsed to empty (rho={rho})")
                    continue
                    
                Hlist.append(H)
            except Exception as e:
                print(f"DCSBM Assortativity failed rho={rho}: {e}")

        return Hlist, None, None, None, None, None


    # --- AXIS 2: DCSBM VARYING DENSITY ---
    elif dataset_name == 'synthetic_dcsbm_varying_density':
        import xgi
        
        n = cfg["networks"][dataset_name]["n"]
        num_groups = cfg["networks"][dataset_name]["num_communities"] 
        seed = cfg["networks"][dataset_name]["seed"]
        
        ratio_range = cfg["networks"][dataset_name]["density_ratio_range"]
        nb_ratio_values = cfg["networks"][dataset_name]["nb_ratio_values"]
        ratiolist = np.linspace(ratio_range[0], ratio_range[1], num=nb_ratio_values)
        
        fixed_rho = 0.8 
        avg_edge_size = 3
        
        rng = np.random.default_rng(seed)
        
        Hlist = []
        for ratio in ratiolist:
            current_avg_degree = int(n * ratio)
            if current_avg_degree < 1: current_avg_degree = 1
            
            g1 = {i: i % num_groups for i in range(n)}
            total_volume = n * current_avg_degree
            num_edges = int(total_volume / avg_edge_size)
            if num_edges < num_groups: num_edges = num_groups
            g2 = {i: i % num_groups for i in range(num_edges)}
            
            k1_vals = rng.poisson(current_avg_degree, n)
            k1_vals = np.maximum(k1_vals, 1)
            k2_vals = rng.poisson(avg_edge_size, num_edges)
            k2_vals = np.maximum(k2_vals, 2)
            
            diff = sum(k1_vals) - sum(k2_vals)
            if diff > 0:
                indices = rng.choice(num_edges, diff, replace=True)
                for i in indices: k2_vals[i] += 1
            elif diff < 0:
                indices = rng.choice(n, abs(diff), replace=True)
                for i in indices: k1_vals[i] += 1
                
            k1 = {i: v for i, v in enumerate(k1_vals)}
            k2 = {i: v for i, v in enumerate(k2_vals)}
            
            M = sum(k1_vals)
            omega = np.zeros((num_groups, num_groups))
            base_share = M / (num_groups * num_groups)
            
            p_in = base_share * (1 + fixed_rho * (num_groups - 1))
            p_out = (M - (p_in * num_groups)) / (num_groups * (num_groups - 1)) if num_groups > 1 else 0
            
            for i in range(num_groups):
                for j in range(num_groups):
                    omega[i,j] = p_in if i == j else p_out
            
            omega_sum = np.sum(omega)
            omega[0,0] += (M - omega_sum)
            
            try:
                H = xgi.dcsbm_hypergraph(k1, k2, g1, g2, omega, seed=seed)
                
                # --- FIX: CLEANUP INVALID EDGES ---
                # Use len(H.edges.members(e))
                invalid_edges = [e for e in H.edges if len(H.edges.members(e)) < 2]
                if invalid_edges:
                    H.remove_edges_from(invalid_edges)

                if H.num_edges == 0:
                    print(f"Warning: Graph collapsed to empty (ratio={ratio})")
                    continue
                    
                Hlist.append(H)
            except Exception as e:
                print(f"DCSBM Density failed ratio={ratio}: {e}")

        return Hlist, None, None, None, None, None
    

    elif dataset_name == 'synthetic_dcsbm_2d_space':
        import xgi     
        # --- CONFIGURATION ---
        n = cfg["networks"][dataset_name]["n"]
        num_groups = cfg["networks"][dataset_name]["num_communities"] 
        seed = cfg["networks"][dataset_name]["seed"]
        
        # Axis 1: Assortativity (Structure)
        # -0.9 (Disassortative Stars) to +0.9 (Assortative Silos)
        rho_range = cfg["networks"][dataset_name]["rho_range"]
        nb_rho_values = cfg["networks"][dataset_name]["nb_rho_values"]
        rholist = np.linspace(rho_range[0], rho_range[1], num=nb_rho_values)
        
        # Axis 2: Density Ratio (Volume)
        # 0.1 (Sparse) to 3.0 (Saturated)
        ratio_range = cfg["networks"][dataset_name]["density_ratio_range"]
        nb_ratio_values = cfg["networks"][dataset_name]["nb_ratio_values"]
        ratiolist = np.linspace(ratio_range[0], ratio_range[1], num=nb_ratio_values)
        
        avg_edge_size = 3
        rng = np.random.default_rng(seed)
        
        Hlist = []
        
        # --- NESTED SWEEP ---
        # Order: For each Structure (rho), test all Densities (ratio)
        for rho in rholist:
            for ratio in ratiolist:
                
                # 1. Determine Target Volume (M)
                current_avg_degree = int(n * ratio)
                if current_avg_degree < 1: current_avg_degree = 1
                
                # 2. Assign Groups
                g1 = {i: i % num_groups for i in range(n)}
                
                total_volume = n * current_avg_degree
                num_edges = int(total_volume / avg_edge_size)
                if num_edges < num_groups: num_edges = num_groups
                g2 = {i: i % num_groups for i in range(num_edges)}
                
                # 3. Generate Degrees (Poisson)
                k1_vals = rng.poisson(current_avg_degree, n)
                k1_vals = np.maximum(k1_vals, 1)
                
                k2_vals = rng.poisson(avg_edge_size, num_edges)
                k2_vals = np.maximum(k2_vals, 2)
                
                # Match Sums (k1 vs k2)
                diff = sum(k1_vals) - sum(k2_vals)
                if diff > 0:
                    indices = rng.choice(num_edges, diff, replace=True)
                    for i in indices: k2_vals[i] += 1
                elif diff < 0:
                    indices = rng.choice(n, abs(diff), replace=True)
                    for i in indices: k1_vals[i] += 1
                
                k1 = {i: v for i, v in enumerate(k1_vals)}
                k2 = {i: v for i, v in enumerate(k2_vals)}
                M = sum(k1_vals)
                
                # 4. Construct Omega (Mixing Matrix)
                # Calculates how much mass is on Diagonal (A) vs Off-Diagonal (B)
                omega = np.zeros((num_groups, num_groups))
                
                # Random Baseline Share per cell
                base_share = M / (num_groups * num_groups) 
                
                if rho >= 0:
                    # ASSORTATIVE: Boost Diagonal
                    # Mass on diagonal scales from Random (M/k) to Full (M)
                    # p_in = base_share * (1 + rho*(k-1))
                    p_in = base_share * (1 + rho * (num_groups - 1))
                    if num_groups > 1:
                        p_out = (M - (p_in * num_groups)) / (num_groups * (num_groups - 1))
                    else:
                        p_out = 0
                else:
                    # DISASSORTATIVE: Deplete Diagonal
                    # Mass on diagonal scales from Random (M/k) to Zero
                    factor = abs(rho)
                    p_in = base_share * (1 - factor)
                    if num_groups > 1:
                        p_out = (M - (p_in * num_groups)) / (num_groups * (num_groups - 1))
                    else:
                        p_out = 0

                # Fill Matrix
                for i in range(num_groups):
                    for j in range(num_groups):
                        omega[i, j] = p_in if i == j else p_out
                
                # Rounding Fix
                omega_sum = np.sum(omega)
                omega[0, 0] += (M - omega_sum)
                
                # 5. Generate & Clean
                try:
                    H = xgi.dcsbm_hypergraph(k1, k2, g1, g2, omega, seed=seed)
                    
                    # Cleanup invalid edges (<2 nodes)
                    invalid_edges = [e for e in H.edges if len(H.edges.members(e)) < 2]
                    if invalid_edges:
                        H.remove_edges_from(invalid_edges)

                    if H.num_edges == 0:
                        print(f"Warning: Empty Graph at rho={rho:.2f}, ratio={ratio:.2f}")
                        # Append empty H to maintain list alignment, or handle in analysis
                        
                    Hlist.append(H)
                    
                except Exception as e:
                    print(f"Gen Failed (rho={rho:.2f}, ratio={ratio:.2f}): {e}")
                    # You might want to append None or an empty graph to keep indices aligned

        return Hlist, None, None, None, None, None

    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")


def extract_subgraph(H:xgi.Hypergraph, edge_roles_mapping: dict,  ratio: float) -> xgi.Hypergraph:
    """
    Extract a subgraph from the hypergraph H by randomly selecting a percentage of its nodes.
    
    Args:
        H (xgi.Hypergraph): The original hypergraph.
        ratio (float): The percentage of nodes to keep in the subgraph (between 0 and 1).
        
    Returns:
        xgi.Hypergraph: The extracted subgraph.
    """
    if not (0 < ratio <= 1):
        raise ValueError("Ratio must be between 0 and 1.")
    
    # Extract the selected hyperedges
    # Step 1: Subset extraction
    selected_hyperedges, reduced_role_dict = extract_hyperedge_subset(edge_roles_mapping, ratio, seed=42)
    print("Number of Selected hyperedges:", len(selected_hyperedges))

    # Step 2: Parallel ID extraction
    selected_hyperedges_ID = get_selected_hyperedge_ids(H, selected_hyperedges)

    subgraph = xgi.subhypergraph(H,edges=selected_hyperedges_ID,keep_isolates=False)
    node_map = {node: i for i, node in enumerate(H.nodes)}

    print(f"Subgraph extracted with {len(subgraph.nodes)} nodes and {len(subgraph.edges)} hyperedges.")

    
    return subgraph, reduced_role_dict, node_map


import xgi
import random

def extract_subgraph_from_nodes(H: xgi.Hypergraph, edge_roles_mapping: dict, ratio: float, seed: int = 42):
    """
    Extract a subgraph by randomly selecting a percentage of nodes, and keeping
    only the hyperedges whose members are entirely within the selected nodes.
    
    Args:
        H (xgi.Hypergraph): The original hypergraph.
        edge_roles_mapping (dict): Dictionary of hyperedges -> {node: role}.
        ratio (float): Ratio of nodes to select (between 0 and 1).
        seed (int): Random seed for reproducibility.
        
    Returns:
        subgraph (xgi.Hypergraph): Extracted sub-hypergraph.
        reduced_role_dict (dict): Filtered edge_roles_mapping for kept hyperedges.
        node_map (dict): Mapping from original node ID to index.
    """
    if not (0 < ratio <= 1):
        raise ValueError("Ratio must be between 0 and 1.")

    random.seed(seed)

    # show connected components of H
    print(f"Original hypergraph has {len(H.nodes)} nodes and {len(H.edges)} hyperedges.")
    num_components = len(list(xgi.connected_components(H)))
    print(f"Number of connected components in the original hypergraph: {num_components}")
    for i, component in enumerate(xgi.connected_components(H)):
        print(f"Component {i}: {len(component)} nodes")
    # Step 1: Select a subset of nodes
    all_nodes = list(H.nodes)
    num_to_select = int(len(all_nodes) * ratio)
    selected_nodes = set(random.sample(all_nodes, num_to_select))
    print(f"Selected {len(selected_nodes)} nodes out of {len(all_nodes)}")

    # Step 2: Keep only hyperedges where all members are in selected_nodes
    reduced_role_dict = {
        edge: roles
        for edge, roles in edge_roles_mapping.items()
        if set(edge).issubset(selected_nodes)
    }
    selected_hyperedges = list(reduced_role_dict.keys())

    print(f"Kept {len(selected_hyperedges)} hyperedges out of {len(edge_roles_mapping)}")

    # Step 3: Map back to edge IDs in H
    selected_hyperedges_ID = []
    for eid in H.edges:
        if frozenset(H.edges.members(eid)) in selected_hyperedges:
            selected_hyperedges_ID.append(eid)

    # Step 4: Build the subgraph
    subgraph = xgi.subhypergraph(H, edges=selected_hyperedges_ID, keep_isolates=False)
    node_map = {node: i for i, node in enumerate(subgraph.nodes)}

    print(f"Subgraph extracted with {len(subgraph.nodes)} nodes and {len(subgraph.edges)} hyperedges.")

    return subgraph, reduced_role_dict, node_map


import random

def extract_hyperedge_subset(role_dict, ratio=0.2, seed=42):
    """
    Randomly extract a subset of hyperedges and return:
    - A list of selected hyperedges
    - A reduced role dictionary

    Parameters:
    -----------
    role_dict : dict
        Dictionary where each key is a hyperedge (typically a tuple, frozenset, or set)
        and each value is a dict of {entity: role}.
    ratio : float
        Fraction of hyperedges to keep (0 < ratio ≤ 1).
    seed : int
        Random seed for reproducibility.

    Returns:
    --------
    selected_hyperedges : list
        List of hyperedges kept (same format as keys in role_dict).
    reduced_role_dict : dict
        Filtered role_dict with only the selected hyperedges.
    """
    random.seed(seed)
    all_hyperedges = list(role_dict.keys())
    num_to_keep = int(len(all_hyperedges) * ratio)
    selected_hyperedges = random.sample(all_hyperedges, num_to_keep)

    reduced_role_dict = {he: role_dict[he] for he in selected_hyperedges}
    print('selected hyperedges:', len(selected_hyperedges))
    print('reduced role dict:', len(reduced_role_dict))
    if len(selected_hyperedges) == 0:
        warnings.warn("No hyperedges selected. Returning empty lists.")
        return [], {}
    
    return selected_hyperedges, reduced_role_dict

import concurrent.futures

def get_selected_hyperedge_ids(H, selected_hyperedges):
    """
    Parallel version to get the list of edge IDs in H whose members match selected_hyperedges.
    """
    selected_set = set(selected_hyperedges)  # Convert for fast lookup

    def check_edge(edge):
        members = frozenset(H.edges.members(edge))  # consistent type for set matching
        return edge if members in selected_set else None

    with concurrent.futures.ThreadPoolExecutor() as executor:
        results = list(executor.map(check_edge, H.edges))

    return [edge for edge in results if edge is not None]


def plot_clustering_across_splits(split_list, output_path="cc_progression.png"):
    """
    Plots the mean local clustering coefficient across a sequence of hypergraph splits.
    
    Parameters:
    - split_list: A list of (Eo, Em) tuples, where Eo is the observed edge list.
    - output_path: Filename for the saved plot.
    """
    clustering_values = []
    split_indices = list(range(len(split_list)))

    for s_idx, split in enumerate(split_list):
        Eo, _ = split # We only analyze the observed hypergraph (Eo)
        
        # 1. Initialize the XGI hypergraph
        H = xgi.Hypergraph()
        H.add_edges_from(Eo)
        
        # 2. Compute local clustering coefficients
        # Returns a dict: {node_id: value}
        cc_dict = xgi.local_clustering_coefficient(H)
        
        # 3. FIX: Cast dict_values to list before computing mean
        if cc_dict:
            mean_cc = np.mean(list(cc_dict.values()))
        else:
            mean_cc = 0.0
            
        clustering_values.append(mean_cc)
        print(f"Split {s_idx}: Mean CC = {mean_cc:.4f}")

    # --- PLOTTING ---
    plt.figure(figsize=(10, 5))
    plt.plot(split_indices, clustering_values, marker='s', markersize=6, 
             linestyle='-', linewidth=2, color='#e67e22', label='Local CC')
    
    # Styling
    plt.title("Hypergraph Structural Evolution: Clustering Coefficient", fontsize=14)
    plt.xlabel("Split Index", fontsize=12)
    plt.ylabel("Mean Clustering Coefficient", fontsize=12)
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.xticks(split_indices)
    plt.legend()
    
    plt.tight_layout()
    if output_path:
        os.makedirs(output_path, exist_ok=True)
        plt.savefig(os.path.join(output_path,'clustering_coefficient.png'))
    plt.show()

    return clustering_values


def calculate_custom_cc(H):
    """
    Calculates Ci based on the formula: 
    Ci = (actual edges among neighbors) / (all possible edges size 2 to |N(i)|)
   
    """
    nodes = list(H.nodes)
    cc_dict = {}
    
    # Pre-fetch all edges as sets for membership testing
    # We only care about edges with size >= 2
    all_edges = [set(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) >= 2]

    for i in nodes:
        # N(i): nodes that share at least one hyperedge with i (excluding i)
        neighbors = set(H.nodes.neighbors(i))
        K = len(neighbors)

        # If there are fewer than 2 neighbors, no hyperedge of size >= 2 can exist
        if K < 2:
            cc_dict[i] = 0.0
            continue

        # 1. Count existing hyperedges that are entirely contained within N(i)
        #
        actual_count = sum(1 for e in all_edges if e.issubset(neighbors))

        # 2. Calculate all possible hyperedges from size 2 to K
        # Formula: 2^K - (size 0) - (size 1) = 2^K - 1 - K
        #
        possible_count = (2**K) - K - 1

        cc_dict[i] = actual_count / possible_count if possible_count > 0 else 0.0
    
    return cc_dict

def plot_ws_clustering_across_splits(split_list, output_path="cc_progression"):
    """
    Plots the mean clustering coefficient across splits using the custom formula.
   
    """
    clustering_values = []
    split_indices = list(range(len(split_list)))

    for s_idx, split in enumerate(split_list):
        Eo, _ = split 
        
        H = xgi.Hypergraph()
        H.add_edges_from(Eo)
        
        # Calculate local Ci and then average them for C
        cc_dict = calculate_custom_cc(H)
        
        if cc_dict:
            mean_cc = np.mean(list(cc_dict.values()))
        else:
            mean_cc = 0.0
            
        clustering_values.append(mean_cc)
        print(f"Split {s_idx}: Mean CC (Size 2 to |N(i)|) = {mean_cc:.6f}")

    # Normalize clustering coefficients
    clustering_values = clustering_values / clustering_values[0]
    # --- PLOTTING ---
    plt.figure(figsize=(10, 5))
    plt.plot(split_indices, clustering_values, marker='o', markersize=6, 
             linestyle='-', linewidth=2, color='#2980b9', label='Custom CC')
    
    plt.title("Hypergraph Evolution: Neighborhood Density (Size 2 to K)", fontsize=14)
    plt.xlabel("Split Index", fontsize=12)
    plt.ylabel("Mean Clustering Coefficient $C$", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xticks(split_indices)
    plt.legend()
    
    plt.tight_layout()
    
    # Handle directory and filename
    if output_path:
        os.makedirs(output_path, exist_ok=True)
        save_file = os.path.join(output_path, 'custom_ws_clustering_coefficient.png')
        plt.savefig(save_file)
        print(f"Plot saved to: {save_file}")
        
    plt.show()

    return clustering_values





import xgi
import random
from math import log, floor, comb
from itertools import combinations
from tqdm.auto import tqdm  # Works in both scripts and Jupyter notebooks

def fast_random_hypergraph(n, ps, order=None, seed=None, max_comb=None, show_progress=True):
    if seed is not None:
        random.seed(seed)
    
    H = xgi.Hypergraph()
    H.add_nodes_from(range(n))

    # Outer loop for different edge orders
    order_iterator = zip(order, ps)
    if show_progress:
        order_iterator = tqdm(list(order_iterator), desc="Orders", leave=True)

    for d, p in order_iterator:
        if p <= 0:
            continue
            
        k = d + 1
        if max_comb is not None:
            max_index = min(comb(n, k),max_comb)
        else:
            max_index = comb(n, k)
        
        if p == 1:
            H.add_edges_from(combinations(range(n), k))
            continue

        log_1_p = log(1.0 - p)
        edges_to_add = []
        current_index = floor(log(random.random()) / log_1_p)
        
        # Inner progress bar tracking the index skip-counting
        pbar = None
        if show_progress:
            pbar = tqdm(total=max_index, desc=f"Order {d}", unit="edge_pos", leave=False)

        while current_index < max_index:
            edge = _index_to_edge_comb(current_index, n, k)
            edges_to_add.append(edge)
            
            if len(edges_to_add) >= 1000:
                H.add_edges_from(edges_to_add)
                edges_to_add = []
            
            # Calculate next jump
            jump = floor(log(random.random()) / log_1_p) + 1
            prev_index = current_index
            current_index += jump
            
            # Update progress bar by the size of the jump
            if pbar:
                pbar.update(min(jump, max_index - prev_index))

        if pbar:
            pbar.close()

        if edges_to_add:
            H.add_edges_from(edges_to_add)

    # return main component
    H_gcc = xgi.largest_connected_hypergraph(H)
    return H_gcc

def _index_to_edge_comb(index, n, m):
    """Generate a hyperedge from an index given the number of nodes and size of hyperedges.

    Imagine that there is a hypergraph with 4 nodes and an edge size of 3.
    We write out each edge incrementing the last entry first, followed by the
    second-to-last entry and so on, with each edge corresponding to an index
    starting at zero. For example, (0, 1, 2) has index 0, (0, 1, 3) has index 0,
    (0, 2, 3) has index 2, and (1, 2, 3) has index 3. This function will, for instance,
    return (0, 2, 3) for index 2, network size 4, and edge size 3.


    In this function, we prohibit multiedges, so each edge corresponds to a
    unique index.

    Parameters
    ----------
    index : int >= 0
        The index of the hyperedge in the list of all possible hyperedges.
    n : int > 0
        The number of nodes
    m : int > 0
        The hyperedge size.

    Returns
    -------
    list
        The hyperedge to which that index corresponds

    See Also
    --------
    _index_to_edge_partition
    _index_to_edge_prod

    References
    ----------
    https://math.stackexchange.com/questions/1227409/indexing-all-combinations-without-making-list
    """
    c = []
    r = index + 1  # makes it zero indexed
    j = -1
    for s in range(1, m + 1):
        cs = j + 1
        while r - comb(n - 1 - cs, m - s) > 0:
            r -= comb(n - 1 - cs, m - s)
            cs += 1
        c.append(cs)
        j = cs
    return c





