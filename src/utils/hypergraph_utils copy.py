import xgi
import pandas as pd
import os
import numpy as np
from src.utils.scrapping import mapping_variations
from omegaconf import DictConfig
#     ----------------------------------------------------------

def create_hypergraph_old(path_folder: str,dataset_name: str) -> xgi.Hypergraph : 

    """
    Generate a hypergraph from a file.

    Args:
        path_file (str): Path to the folder containing the csv data.
        dataset_name (str): Name of the dataset to be used for creating the hypergraph. 
    Returns:
        xgi.Hypergraph: The generated hypergraph.
    """
    # Find the CSV file in the folder
    csv_files = [f for f in os.listdir(path_folder) if f.endswith('.csv')]
    if len(csv_files) != 1:
        raise ValueError("The folder must contain exactly one CSV file.")
    
    # Load the hypergraph from the file
    file_path = os.path.join(path_folder, csv_files[0])
    dataframe = pd.read_csv(file_path)
    
    if dataset_name == 'WORLDREP':
        countries_groups = []
        # Create a hypergraph where each EventID corresponds to a hyperedge
        for event_id, group in dataframe.groupby("EventID"):
            countries = group[["Country1", "Country2"]].values.flatten()
            countries = [country for country in countries if pd.notna(country)]  # Remove NaN values
            countries_groups.append(countries)

        # Create the hypergraph 
        H = xgi.Hypergraph()
        # add hyperedges (countries) to the hypergraph
        H.add_edges_from(countries_groups)
        print(f"Hypergraph created with {len(countries_groups)} hyperedges.")

    elif dataset_name == 'US_Cables':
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


        cable_country_entities_to = []
        cable_city_entities_to = []
        cable_country_entities_from = []
        cable_city_entities_from = []

        confidential_cable = 0
        unclassified_cable = 0

        for _, cable in dataframe.iterrows():
            from_column_value = str(cable.get('From', ''))
            to_column_value = str(cable.get('To', ''))


            entities_from = [entity.strip() for entity in from_column_value.split('|') if entity.strip()]
            entities_to = [entity.strip() for entity in to_column_value.split('|') if entity.strip()]


            # FROM mappings: match using known country/city sets
            cities_from = []
            countries_from = []
            for e in entities_from:
                matched_city = next((city for city in all_cities_from if city in e), e)
                matched_country = next((country for country in all_countries_from if country in e), e)
                cities_from.append(matched_city)
                countries_from.append(matched_country)

            # TO mappings: match using known country/city sets
            cities_to = []
            countries_to = []
            for e in entities_to:
                matched_city = next((city for city in all_cities_to if city in e), e)
                matched_country = next((country for country in all_countries_to if country in e), e)
                cities_to.append(matched_city)
                countries_to.append(matched_country)


            # Deduplicate entities
            countries_to = deduplicate_preserve_order(countries_to)
            cities_to = deduplicate_preserve_order(cities_to)
            countries_from = deduplicate_preserve_order(countries_from)
            cities_from = deduplicate_preserve_order(cities_from)

            # Append to hyperedge lists
            cable_country_entities_to.append(countries_to)
            cable_city_entities_to.append(cities_to)
            cable_country_entities_from.append(countries_from)
            cable_city_entities_from.append(cities_from)

        ## FOR NOW cable_country_entities_to and cable_country_entities_from have still names that are unregistered in the dicts mapping! 
        # TEMPORARY SOLUTION REMOVE ALL ITEMS POSING PROBLEM
        def filter_by_allowed(items_list, allowed_set):
            return [[item for item in inner if item in allowed_set] for inner in items_list]
        for sublist in cable_country_entities_to:
            print("Before filtering (cable_country_entities_to):")
            print(sublist)
            clean_sublist = []
            for item in sublist:
                if item in all_countries_to:
                    clean_sublist.append(item)
                else:
                    print(f"Removing unregistered country: {item}")
            print(f"Cleaned sublist: {clean_sublist}")

        # Filter
        cable_country_entities_to = [
            [item for item in sublist if item in all_countries_to]
            for sublist in cable_country_entities_to
        ]

        print("\nAfter filtering (cable_country_entities_to):")
        for sublist in cable_country_entities_to:
            print(sublist)

        # Clean each list by filtering only allowed entries
        cable_country_entities_to = filter_by_allowed(cable_country_entities_to, all_countries_to)
        cable_city_entities_to = filter_by_allowed(cable_city_entities_to, all_cities_to)
        cable_country_entities_from = filter_by_allowed(cable_country_entities_from, all_countries_from)
        cable_city_entities_from = filter_by_allowed(cable_city_entities_from, all_cities_from)

        print('Countries To',cable_city_entities_to)
        print('Cities to',cable_city_entities_to)
        # --- Merge 'to' and 'from' by cable ---
        cable_country_entities = [
            list(set(to + from_)) for to, from_ in zip(cable_country_entities_to, cable_country_entities_from)
        ]

        cable_city_entities = [
            list(set(to + from_)) for to, from_ in zip(cable_city_entities_to, cable_city_entities_from)
        ]

        unique_countries = set(country for cable in cable_country_entities for country in cable)
        unique_cities = set(city for cable in cable_city_entities for city in cable)
        # --- Create Hypergraphs ---
        H_country = xgi.Hypergraph()
        H_city = xgi.Hypergraph()

        H_country.add_edges_from(cable_country_entities)
        H_city.add_edges_from(cable_city_entities)

        print(f"US Cables Country-based Hypergraph created with {len(cable_country_entities)} hyperedges.")
        print(f"US Cables City-based Hypergraph created with {len(cable_city_entities)} hyperedges.")
        # Plot hypergraph properties
        print(f"Number of nodes in country hypergraph: {len(H_country.nodes)}")
        print(f"Number of nodes in city hypergraph: {len(H_city.nodes)}")

        return H_country, H_city


import xgi
import pandas as pd
import os
import warnings
from src.utils.scrapping import mapping_variations


def deduplicate_preserve_order(items):
    seen = set()
    return [x for x in items if not (x in seen or seen.add(x))]


def create_hypergraph(path_folder: str, dataset_name: str,cfg: DictConfig) -> xgi.Hypergraph:
    csv_files = [f for f in os.listdir(path_folder) if f.endswith('.csv')]
    if len(csv_files) != 1:
        raise ValueError("The folder must contain exactly one CSV file.")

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
        return H

    elif dataset_name == 'US_Cables':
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
        # Print number of entities in mapping variations
        
        if cfg.networks.EDVW_params.EDVW == True:

            cable_country_entities = []
            counter_group_irregularities = 0
            irregularities = []
            NA_counter = 0
            sender_receiver_map = []
            for _, cable in dataframe.iterrows():
                entities_from_to = {}
                combined_entities = []
                canonical_id = cable.get('Canonical ID', 'UNKNOWN_ID')
                print('canonical_id',canonical_id)
                print('cable to ',cable['To'])
                print('cable from',cable['From'])
                for direction in ['From', 'To']:
                    #print('direction',direction)
                    raw_value = str(cable.get(direction, ''))
                    raw_entities = [e.strip() for e in raw_value.split('|') if e.strip()]

                    for raw_e in raw_entities:
                        #print('combined_entities',combined_entities)
                        #print('raw_entities',raw_entities)
                        matched = False  # <- track whether anything matched
                        # Special case: Group Destinations => interpret as a city
                        if raw_e.startswith("Group Destinations "):
                            city_name = raw_e[len("Group Destinations "):].strip()
                            if direction == 'From':
                                if city_name in all_cities_from:
                                    combined_entities.append(city_name)
                                    matched = True
                            else:
                                if city_name in all_cities_to:
                                    combined_entities.append(city_name)
                                    matched = True
                            if not matched:
                                """
                                warnings.warn(
                                    f"[{canonical_id}] No match for city '{city_name}' from Group Destinations", RuntimeWarning
                                )
                                """
                                counter_group_irregularities += 1
                            continue  # whether matched or not, go to next entity

                        e = raw_e.strip()

                        
                        # Step 1: Known sets
                        if direction == 'From':
                            if e in all_countries_from or e in all_organisations_from or e in all_us_offices_from or e in all_individuals_from:
                                combined_entities.append(e)
                                matched = True
                        else:
                            if e in all_countries_to or e in all_organisations_to or e in all_us_offices_to or e in all_individuals_to:
                                combined_entities.append(e)
                                matched = True
                        if matched:
                            continue

                        # Step 2: Variation mappings
                        if e in variation_to_country_from:
                            combined_entities.append(variation_to_country_from[e])
                            matched = True
                        elif e in variation_to_country_to:
                            combined_entities.append(variation_to_country_to[e])
                            matched = True
                        elif e in variation_to_organisation:
                            combined_entities.append(variation_to_organisation[e])
                            matched = True
                        elif e in variation_to_us_office:
                            combined_entities.append(variation_to_us_office[e])
                            matched = True
                        elif e in variation_to_individual:
                            combined_entities.append(variation_to_individual[e])
                            matched = True
                        if matched:
                            continue

                        # Step 3: Partial match fallback using in-string matching
                        if direction == 'From':
                            matched_country = next((country for country in all_countries_from if country in e), None)
                        else:
                            matched_country = next((country for country in all_countries_to if country in e), None)
                        if matched_country:
                            combined_entities.append(matched_country)
                            matched = True
                            continue

                        # Step 4: Hardcoded exception
                        if e == "NATO - European Union Cooperative":
                            combined_entities.append("NATO")
                            matched = True
                            continue
                        if e == 'Côte d''Ivoire Abidjan':
                            combined_entities.append("Côte d'Ivoire")
                            matched = True
                            continue
                        if e == 'RUEUITH TLO ANKARA TU':
                            combined_entities.append("Turkey")
                            matched = True
                            continue
                        if e == 'Europe U.S. Mission to European Union (formerly EC) (Brussels)':
                            combined_entities.append("U.S. Mission to European Union (formerly EC) (Brussels)")
                            matched = True
                            continue
                        if e== 'RUAYJAA CTF':
                            combined_entities.append("Task Force Seven Two")
                            matched = True
                            continue
                        if 'Ivoire Abidjan' in e:
                            combined_entities.append("Côte d'Ivoire")
                            matched = True
                            continue
                        if e == 'RUEHPS USOFFICE PRISTINA':
                            combined_entities.append("United States National Intelligence Cell")
                            matched = True
                            continue
                        # Step 5: Final warning only if nothing matched
                        
                        if not matched and raw_e != '-- N/A or Blank --':
                            """
                            warnings.warn(
                                f"[{canonical_id}] No match found for entity '{raw_e}' in direction '{direction}'. "
                                f"Tried known sets, variation mappings, and substring fallback.", RuntimeWarning
                            )
                            """
                            irregularities.append((raw_e))
                        print('combined_entities',combined_entities)
                        if combined_entities != []:
                            added_entity = combined_entities[-1]
                            print('added_entity',added_entity)
                        if added_entity:
                            entities_from_to.setdefault(added_entity, []).append(direction)
                cable_country_entities.append(deduplicate_preserve_order(combined_entities))
                sender_receiver_map.append(entities_from_to) # Store the mapping of sender/receiver entities

            # Create country-level hypergraph
            H = xgi.Hypergraph()
            H.add_edges_from(cable_country_entities)
            print(f"US Cables High-level Hypergraph created with {len(cable_country_entities)} hyperedges.")
            print(f"Number of nodes in country hypergraph: {len(H.nodes)}")
            print(f"Found {len(irregularities)} irregularities in entity matching.")
            print(f"Unique irregularities count: {len(set(irregularities))}")
            print("Unique irregularities:", pd.DataFrame(irregularities).value_counts())
            print("Number of irregularities in group destinations",counter_group_irregularities)  


            # Compute Transition Matrix for Random Walk on EDVW Hypergraph

            m = len(cable_country_entities) #Number of hyperedges
            n = len(H.nodes) #Number of nodes   
            if cfg.networks.EDVW_params.W_type == 'uniform':
                # Uniform weights
                W = np.ones([n, m])
            W = np.zeros([n, m])
            R = np.zeros([m, n])
            node_map = {node: i for i, node in enumerate(H.nodes)}
            for i, edge in enumerate(cable_country_entities):
                for node in edge:
                    if node in H.nodes: #check that the node naming is consistent
                        node_index = node_map[node]
                        print('sender_receiver_map',sender_receiver_map[i])
                        node_direction = sender_receiver_map[i][node]
                        if node_direction == 'To':
                            R[i,node_index, i] = 2
                        else:
                            R[i, node_index] = 1
            print(f"Number of edges in the hypergraph: {len(H.edges)}")
            print('shape of R',np.shape(R))
            print('shape of W',np.shape(W))

        else:
            cable_country_entities = []
            counter_group_irregularities = 0
            irregularities = []
            NA_counter = 0

            for _, cable in dataframe.iterrows():
                combined_entities = []
                canonical_id = cable.get('Canonical ID', 'UNKNOWN_ID')

                for direction in ['From', 'To']:
                    raw_value = str(cable.get(direction, ''))
                    raw_entities = [e.strip() for e in raw_value.split('|') if e.strip()]

                    for raw_e in raw_entities:
                        matched = False  # <- track whether anything matched
                        # Special case: Group Destinations => interpret as a city
                        if raw_e.startswith("Group Destinations "):
                            city_name = raw_e[len("Group Destinations "):].strip()
                            if direction == 'From':
                                if city_name in all_cities_from:
                                    combined_entities.append(city_name)
                                    matched = True
                            else:
                                if city_name in all_cities_to:
                                    combined_entities.append(city_name)
                                    matched = True
                            if not matched:
                                """
                                warnings.warn(
                                    f"[{canonical_id}] No match for city '{city_name}' from Group Destinations", RuntimeWarning
                                )
                                """
                                counter_group_irregularities += 1
                            continue  # whether matched or not, go to next entity

                        e = raw_e.strip()

                        
                        # Step 1: Known sets
                        if direction == 'From':
                            if e in all_countries_from or e in all_organisations_from or e in all_us_offices_from or e in all_individuals_from:
                                combined_entities.append(e)
                                matched = True
                        else:
                            if e in all_countries_to or e in all_organisations_to or e in all_us_offices_to or e in all_individuals_to:
                                combined_entities.append(e)
                                matched = True
                        if matched:
                            continue

                        # Step 2: Variation mappings
                        if e in variation_to_country_from:
                            combined_entities.append(variation_to_country_from[e])
                            matched = True
                        elif e in variation_to_country_to:
                            combined_entities.append(variation_to_country_to[e])
                            matched = True
                        elif e in variation_to_organisation:
                            combined_entities.append(variation_to_organisation[e])
                            matched = True
                        elif e in variation_to_us_office:
                            combined_entities.append(variation_to_us_office[e])
                            matched = True
                        elif e in variation_to_individual:
                            combined_entities.append(variation_to_individual[e])
                            matched = True
                        if matched:
                            continue

                        # Step 3: Partial match fallback using in-string matching
                        if direction == 'From':
                            matched_country = next((country for country in all_countries_from if country in e), None)
                        else:
                            matched_country = next((country for country in all_countries_to if country in e), None)
                        if matched_country:
                            combined_entities.append(matched_country)
                            matched = True
                            continue

                        # Step 4: Hardcoded exception
                        if e == "NATO - European Union Cooperative":
                            combined_entities.append("NATO")
                            matched = True
                            continue
                        if e == 'Côte d''Ivoire Abidjan':
                            combined_entities.append("Côte d'Ivoire")
                            matched = True
                            continue
                        if e == 'RUEUITH TLO ANKARA TU':
                            combined_entities.append("Turkey")
                            matched = True
                            continue
                        if e == 'Europe U.S. Mission to European Union (formerly EC) (Brussels)':
                            combined_entities.append("U.S. Mission to European Union (formerly EC) (Brussels)")
                            matched = True
                            continue
                        if e== 'RUAYJAA CTF':
                            combined_entities.append("Task Force Seven Two")
                            matched = True
                            continue
                        if 'Ivoire Abidjan' in e:
                            combined_entities.append("Côte d'Ivoire")
                            matched = True
                            continue
                        if e == 'RUEHPS USOFFICE PRISTINA':
                            combined_entities.append("United States National Intelligence Cell")
                            matched = True
                            continue
                        # Step 5: Final warning only if nothing matched
                        
                        if not matched and raw_e != '-- N/A or Blank --':
                            """
                            warnings.warn(
                                f"[{canonical_id}] No match found for entity '{raw_e}' in direction '{direction}'. "
                                f"Tried known sets, variation mappings, and substring fallback.", RuntimeWarning
                            )
                            """
                            irregularities.append((raw_e))

                cable_country_entities.append(deduplicate_preserve_order(combined_entities))

            # Create country-level hypergraph
            H = xgi.Hypergraph()
            H.add_edges_from(cable_country_entities)
            print(f"US Cables High-level Hypergraph created with {len(cable_country_entities)} hyperedges.")
            print(f"Number of nodes in country hypergraph: {len(H.nodes)}")
            print(f"Found {len(irregularities)} irregularities in entity matching.")
            print(f"Unique irregularities count: {len(set(irregularities))}")
            print("Unique irregularities:", pd.DataFrame(irregularities).value_counts())
            print("Number of irregularities in group destinations",counter_group_irregularities)
            
        return H

