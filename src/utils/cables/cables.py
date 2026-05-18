from src.utils.scrapping import mapping_variations_clean
from src.utils.hypergraph_utils import parse_year_range, extract_year_from_cable_date
import pandas as pd
import os

def generate_causal_trajectories_from_cables(path_folder, dataset_name, cfg, max_traj, min_length):
    """
    Takes the raw cables dataframe and configuration, applies the exact entity 
    cleaning rules, and generates causal multi-hop trajectories over time.
    """


    print('Loading dataset from folder:', path_folder)
    csv_files = [f for f in os.listdir(path_folder) if f.endswith('.csv')]
    
    if len(csv_files) != 1:
        raise ValueError(f"The folder must contain exactly one CSV file, but found {len(csv_files)}.")

    file_path = os.path.join(path_folder, csv_files[0])
    dataframe = pd.read_csv(file_path)
    
    if dataset_name in ['US_Cables_Clean_City', 'US_Cables_Clean_City_Ind', 'US_Cables_Clean_City_test', 'US_Cables_Unclassified']:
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
        
        # Sorting block
        all_countries_from = sorted(all_countries_from)
        all_countries_to = sorted(all_countries_to)
        all_cities_from = sorted(all_cities_from)
        all_cities_to = sorted(all_cities_to)
        all_us_offices_from = sorted(all_us_offices_from)
        all_us_offices_to = sorted(all_us_offices_to)
        
        counter_group_irregularities = 0
        irregularities = []
        temporal_cables = [] # NEW: Stores valid cables with exact parsed dates

        timespan = cfg['networks'][dataset_name]['timespan']
        print('timespan', timespan)
        start_year, end_year = parse_year_range(timespan)

        if dataset_name == 'US_Cables_Unclassified':
            # Filter out rows with 'Current Classification' not in the allowed values
            dataframe = dataframe[dataframe['Current Classification'].isin(['UNCLASSIFIED', 'UNCLASSIFIED,FOR OFFICIAL USE ONLY'])]
        
        for _, cable in dataframe.iterrows():
            date_str = cable.get('Date')  
            year = extract_year_from_cable_date(date_str)

            if year is not None and start_year <= year <= end_year:
                cable_entities_dict = {}
                canonical_id = cable.get('Canonical ID', 'UNKNOWN_ID')
                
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
                            if matched_entity in cable_entities_dict:
                                if direction not in cable_entities_dict[matched_entity]:
                                    cable_entities_dict[matched_entity].append(direction)
                            else:
                                cable_entities_dict[matched_entity] = [direction]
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
                            if matched_entity in cable_entities_dict:
                                if direction not in cable_entities_dict[matched_entity]:
                                    cable_entities_dict[matched_entity].append(direction)
                            else:
                                cable_entities_dict[matched_entity] = [direction]
                            continue

                        # Step 5: Final warning only if nothing matched
                        if not matched and raw_e != '-- N/A or Blank --':
                            irregularities.append(raw_e)

                # =====================================================================
                # NEW LOGIC: Extract exactly who sent, who received, and the exact date
                # =====================================================================
                senders = [ent for ent, dirs in cable_entities_dict.items() if 'From' in dirs]
                receivers = [ent for ent, dirs in cable_entities_dict.items() if 'To' in dirs]
                
                # Try to parse the date so we can sort properly by time (not just year)
                parsed_date = pd.to_datetime(date_str, format="%m.%d.%Y_%I:%M%p_%A", errors='coerce')                
                if senders and receivers and pd.notna(parsed_date):
                    temporal_cables.append({
                        'date': parsed_date,
                        'from': senders,
                        'to': receivers
                    })

        print(f"Total valid temporal cables extracted: {len(temporal_cables)}")
        print(f"Found {len(irregularities)} irregularities in entity matching.")
        
        # =====================================================================
        # Build Causal Trajectories
        # =====================================================================
        # 1. Sort cables chronologically by exact date
        sorted_cables = sorted(temporal_cables, key=lambda x: x['date'])
        active_paths = {}
        all_trajectories = set()
        node_map = {}
        num_traj = 0
        for cable in sorted_cables:
            senders = cable['from']
            receivers = cable['to']
            new_paths_for_receivers = {r: [] for r in receivers}
            
            for sender in senders:
                # If sender has a history, get it. Otherwise, start a new path.
                if sender in active_paths and len(active_paths[sender]) > 0:
                    histories = active_paths[sender]
                else:
                    histories = [[sender]]
                    
                for receiver in receivers:
                    for history in histories:
                        # Prevent infinite loops (e.g. Paris -> London -> Paris)
                        if receiver not in history:
                            new_trajectory = history + [receiver]
                            new_paths_for_receivers[receiver].append(new_trajectory)
                            
                            # Save it as a valid trajectory if it's at least A -> B -> C (3 nodes)
                            if num_traj > max_traj :
                                break
                            if len(new_trajectory) >= min_length: 
                                all_trajectories.add(tuple(new_trajectory))
                                num_traj += 1

            
            # Update the global active paths with the newly formed paths for the receivers
            for receiver, paths in new_paths_for_receivers.items():
                if receiver not in active_paths:
                    active_paths[receiver] = []
                # Optional: limit history size here if memory becomes an issue on massive datasets
                active_paths[receiver].extend(paths)
                
        print(f"Generated {len(all_trajectories)} causal trajectories.")
        
        all_trajectories = [list(traj) for traj in all_trajectories]
        all_nodes = sorted(set(node for traj in all_trajectories for node in traj))
        node_map = {node : idx for idx, node in enumerate(all_nodes)}
        return all_trajectories, active_paths, node_map

    else:
        raise ValueError(f"Dataset {dataset_name} is not supported by this function.")
    



def convert_traj(all_traj, node_map) : 

    print('node_map',node_map)
    converted_traj = []
    for traj in all_traj : 
        converted_traj.append([node_map[node] for node in traj])

    return converted_traj