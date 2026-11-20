# Setup
The easiest way to run these demonstrations is to use Google Colab.
- Go to [Google Colab](https://colab.research.google.com/). 
- A popup should appear to "Open notebook". 
- Under GitHub, click "Include private repos." The first time you do this, you will need to autheticate and allow Colab access to your Github repos.
- Select the main repo (mechanochem-courses/walrus-tusk). 
- Under path, click 'Open "<name>.ipynb" in new tab', where <name> is the notebook name
- A new tab should open with this notebook. Click "Shift + Enter" to run each cell.

Alternatively, you can clone the repo and run locally. 

# Colab API key for github
You will need to add the following API key to have read-only access to the repo on google collab.

1. Click on the Secrets "key" on the left-side banner.
2. Name the secret `GITHUB_TOKEN`.
3. Enter for value: `<your fine-grained token with read access>`



# Demo data
The demo files in `demo_data/` use the damage field from the publicly released
material fracturing dataset
([Scientific Data paper](https://doi.org/10.1038/s41597-025-06412-8);
[Hugging Face dataset](https://huggingface.co/datasets/smartFRACs/material_fracturing)).
The remaining fields were derived from it with the code in this repository.
Please cite the original paper if you use this data.
