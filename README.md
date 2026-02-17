# AI Image Manager
Local ingestion and generation tool. 

## Setup
1. `python -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`

## Usage
- Ingest: `python image_manager.py ingest /path/to/imgs`
- Gen: `python image_manager.py generate --prompt "nature"`
- List: `python image_manager.py list --all`
