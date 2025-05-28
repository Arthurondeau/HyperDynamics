#!/bin/bash

# Setup script for the HyperDN environment

# Define the path to the environment.yml file
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_YML_PATH="$SCRIPT_DIR/environment_scrap_wikileaks.yml"

# Create a new conda environment using the environment.yml file
echo "Creating the Wikileaks scrapping conda environment..."
conda env create -f "$ENV_YML_PATH"

# Activate the environment
echo "Activating the Wikileaks Scrapping environment..."
conda activate "wikileaks_scrap"

# Verify installation of dependencies
echo "Verifying installed packages..."
#conda list

echo "Setup complete. The Wikileaks scrapping environment is ready to use."

# Set up the PYTHONPATH to include the project directory
export SCRIPTDIR=$(dirname "$(realpath "$0")")
export BASEDIR=$(realpath "$SCRIPTDIR/..")
export PYTHONPATH="$BASEDIR:$PYTHONPATH"