import xgi
import pandas as pd
import os
import warnings
from src.utils.scrapping import mapping_variations, mapping_variations_clean
from omegaconf import DictConfig
import numpy as np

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

def create_hypergraph(path_folder: str, dataset_name: str, cfg: DictConfig) -> xgi.Hypergraph:

    allowed_datasets = {
        'US_Cables', 'WORLDREP', 'US_Cables_Unclassified',
        'US_Cables_Clean', 'US_Cables_Clean_Ind',
        'US_Cables_Clean_Country', 'US_Cables_Clean_City',
        'US_Cables_Clean_City_test', 'US_Cables_Clean_Country_Ind',
        'US_Cables_Clean_City_Ind'
    }

    if dataset_name in allowed_datasets:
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
        return H, None, None, None, None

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

            return H, R, W, edge_role_mapping, node_map, edge_ID_mapping
        else:
            print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
            return H, None, W, edge_role_mapping, node_map, edge_ID_mapping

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

                return H, R, W, edge_role_mapping, node_map, edge_ID_mapping
            else:
                print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
                return H, None, W, edge_role_mapping, node_map, edge_ID_mapping
            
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

                return H, R, W, edge_role_mapping, node_map, edge_ID_mapping
            else:
                print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
                return H, None, W, edge_role_mapping, node_map, edge_ID_mapping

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

                return H, R, W, edge_role_mapping, node_map, edge_ID_mapping
            else:
                print("EDVW is set to False, returning only the hypergraph and W with cables entities.")
                return H, None, W, edge_role_mapping, node_map, edge_ID_mapping
            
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
        return H, None, None, edge_role_mapping, node_map, None
    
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

            return H, R, W, edge_role_mapping, node_map, None
        else:
            return H, None, W, None, node_map, None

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

        return H, None, None, edge_role_mapping, node_map, None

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

        return H, None, None, edge_role_mapping, node_map, None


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

            return H, None, None, edge_role_mapping, node_map, None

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

        return H, None, None, edge_role_mapping, node_map, None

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

        return H, None, None, edge_roles_final, node_map, None

    # --- LOGIC FOR SYNTHETIC DATASETS ---
    elif dataset_name.startswith("synthetic_"):
        
        # 1. Parse the motif type from the string
        # distinct part comes after "synthetic_"
        motif_type = dataset_name.replace("synthetic_", "")
        
        # 2. Define settings based on the motif type (Nodes per motif, etc.)
        # You can adjust 'num_motifs' to change the graph size
        num_motifs = 20 
        
        if 'h3' in motif_type:
            nodes_per_motif = 3
        elif 'h4' in motif_type:
            nodes_per_motif = 4
        elif 'h10' in motif_type:
            nodes_per_motif = 10
        else:
            # Default fallback if naming is unclear
            print(f"Warning: Could not infer order from '{motif_type}'. Assuming order 3.")
            nodes_per_motif = 3

        # 3. Generate the motifs
        current_node = 0
        for _ in range(num_motifs):
            nodes = list(range(current_node, current_node + nodes_per_motif))
            
            # --- MOTIF CONSTRUCTION RULES ---
            
            # H-3 (3 Nodes)
            if motif_type == 'h3_wedge':
                # A-B, B-C (Open chain)
                H.add_edge((nodes[0], nodes[1]))
                H.add_edge((nodes[1], nodes[2]))
                
            elif motif_type == 'h3_cycle':
                # A-B, B-C, C-A (Triangle loop, no green face)
                H.add_edge((nodes[0], nodes[1]))
                H.add_edge((nodes[1], nodes[2]))
                H.add_edge((nodes[2], nodes[0]))
                
            elif motif_type == 'h3_pure':
                # Green face only
                H.add_edge(tuple(nodes))
                
            elif motif_type == 'h3_supported_wedge':
                # Green face + 2 edges
                H.add_edge(tuple(nodes))
                H.add_edge((nodes[0], nodes[1]))
                H.add_edge((nodes[1], nodes[2]))
                
            elif motif_type == 'h3_full_simplex':
                # Green face + 3 edges
                H.add_edge(tuple(nodes))
                H.add_edge((nodes[0], nodes[1]))
                H.add_edge((nodes[1], nodes[2]))
                H.add_edge((nodes[2], nodes[0]))

            # H-4 (4 Nodes)
            elif motif_type == 'h4_empty_tetrahedron':
                # 4 Faces (Triangles), Empty Volume
                H.add_edge((nodes[0], nodes[1], nodes[2]))
                H.add_edge((nodes[0], nodes[1], nodes[3]))
                H.add_edge((nodes[0], nodes[2], nodes[3]))
                H.add_edge((nodes[1], nodes[2], nodes[3]))
                
            elif motif_type == 'h4_boss_subordinates':
                # 1 Volume + 3 pairwise to node 0
                H.add_edge(tuple(nodes))
                H.add_edge((nodes[0], nodes[1]))
                H.add_edge((nodes[0], nodes[2]))
                H.add_edge((nodes[0], nodes[3]))

            # H-10 (10 Nodes)
            elif motif_type == 'h10_matryoshka':
                # Nested: H10 contains two H5s
                H.add_edge(tuple(nodes))        # The 10-node edge
                H.add_edge(tuple(nodes[0:5]))   # First 5
                H.add_edge(tuple(nodes[5:10]))  # Last 5
                
            else:
                raise ValueError(f"Motif pattern '{motif_type}' is not implemented.")

            current_node += nodes_per_motif
            
        print(f"Generated synthetic graph '{motif_type}': {H.num_nodes} nodes, {H.num_edges} edges.")
        return H, None, None, None, None, None

    elif dataset_name == 'watts_strogatz_hypergraph_probability': 
        n = cfg["networks"][dataset_name]["n"]
        d = cfg["networks"][dataset_name]["d"] # Edge size
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        l = cfg["networks"][dataset_name]["l"] # Overlap between edges
        prange = cfg["networks"][dataset_name]["p"] # The rewiring probability
        nb_p_values = cfg["networks"][dataset_name]["nb_p_values"]
        plist = np.linspace(prange[0],prange[1],num=nb_p_values)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for p in plist]

        return Hlist, None, None, None, None, None
    
    elif dataset_name == 'watts_strogatz_hypergraph_size': 
        n = cfg["networks"][dataset_name]["n"]
        drange = cfg["networks"][dataset_name]["d"] # Edge size
        k = cfg["networks"][dataset_name]["k"] # Number of edges of which a node is a part. Should be a multiple of 2.
        l = cfg["networks"][dataset_name]["l"] # Overlap between edges
        p = cfg["networks"][dataset_name]["p"] # The rewiring probability
        nb_d_values = cfg["networks"][dataset_name]["nb_d_values"]
        dlist = np.linspace(drange[0],drange[1],num=nb_d_values).astype(int)
        seed = cfg["networks"][dataset_name]["seed"]
        Hlist = [xgi.watts_strogatz_hypergraph(n=n,d=d,k=k,l=l,p=p,seed=seed) for d in dlist]

        return Hlist, None, None, None, None, None

    elif dataset_name == 'watts_strogatz_hypergraph_overlap': 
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
