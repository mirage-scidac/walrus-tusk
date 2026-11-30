# Setup
The easiest way to run these demonstrations is to use Google Colab.
- Go to [Google Colab](https://colab.research.google.com/). 
- A popup should appear to "Open notebook". Choose "GitHub".
- Enter the repository `mirage-scidac/walrus-tusk`.
- Under path, click 'Open "<name>.ipynb" in new tab', where <name> is the notebook name
- A new tab should open with this notebook. Click "Shift + Enter" to run each cell.

Alternatively, you can clone the repo and run locally. 

# Demo data
The demo files in `demo_data/` use the damage field from the publicly released
material fracturing dataset
([Scientific Data paper](https://doi.org/10.1038/s41597-025-06412-8);
[Hugging Face dataset](https://huggingface.co/datasets/smartFRACs/material_fracturing)).
The source data are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: one trajectory
(128 x 128, 16 and 40 time steps) was extracted and converted to The Well HDF5 format, and the
remaining fields were derived from the damage field with the code in this repository.
Please cite the original paper if you use this data.
