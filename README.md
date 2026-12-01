Use Python 3.11 for this project. PyAudio is configured to work with the project's Python 3.11 environment.
Create a virtual environment: python -m venv venv
Make sure the virtual environment is activated before installing packages or running the project.
All currently required Python packages are listed in: requirements.txt
Install them using: pip install -r requirements.txt
If you add a new package during development, install it normally: pip install package-name
And update requirements.txt afterwards
Create a file named: .env in the root directory of the project, at the same level as requirements.txt.
Important: Never commit .env to GitHub.
Make sure .env is included in .gitignore: .env
This prevents API keys from accidentally being pushed to the repository.
Execute app.py inside the folder frontend, that's the project's code
It'll be like this "" PS C:\Users\syogi\OneDrive\Desktop\proj-ph-1\frontend> python app.py "" in the terminal

Make sure:

Python 3.11 is installed.
The project's virtual environment is activated.
Dependencies from requirements.txt are installed.
The .env file has been created.
Required API keys have been added to .env.
.env is not committed to GitHub.


use  python dashboard.py to run the new code by being in the main folder




## API configuration (Firecrawl image search)

Copy `.env.example` to `.env` in the project root and set `OPENAI_API_KEY` and `FIRECRAWL_API_KEY`. The image-search integration now calls Firecrawl v2 Search with `sources: ["images"]`; the old SerpAPI `API_KEY` variable is no longer used. Keep `.env` private and never commit it.

Firecrawl image search returns image candidates; Voice2Vision still downloads and validates those candidates using its existing image-download pipeline. Search results can vary, and some image hosts may block direct downloads.
