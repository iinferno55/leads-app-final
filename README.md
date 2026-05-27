# Cold Calling Leads — Solo-Owner Local Businesses

A **Streamlit** web app that scrapes **Google Maps** for local businesses and uses **Google Gemini** to detect solo-owned businesses—ideal for cold calling leads.

## Features

- **Sidebar**: City (default Dallas), business type dropdown (plumber, HVAC, electrician, locksmith, garage door, roofer, dentist, chiropractor), max pages (1–10), **Start Scraping** button
- **Live UI**: Progress bar, status messages, real-time table preview as results come in
- **Results table**: business_name, address, phone, website, owner_name, confidence_score, num_reviews
- **Download**: "Download Solo Owners CSV" for rows where solo owner confidence > 0.7
- **Owner detection**: Gemini analyzes review text to infer a single dominant owner (e.g. "Josh did amazing work") and outputs JSON with `owner_name`, `solo`, `confidence`, `reason`

## Requirements

- **Python 3.10+**
- **Google Gemini API key** (set `GOOGLE_API_KEY` in environment)
- **Playwright** Chromium (installed via `playwright install chromium`)

## Setup

### 1. Clone or copy this folder

```bash
cd maps-leads-app
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
playwright install chromium
```

### 4. Configure Gemini

- Get an API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
- Set it in your environment (or in a `.env` file):

```bash
set GOOGLE_API_KEY=your_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually http://localhost:8501).

## Usage

1. Set **City** (e.g. Dallas) and **Business type** (e.g. plumber).
2. Choose **Max result pages** (more pages = more businesses, longer run).
3. Click **Start Scraping**.
4. Watch progress and the live table; when finished, use **Download Solo Owners CSV** to export leads with solo owner confidence > 0.7.

## Project layout

```
maps-leads-app/
├── app.py                 # Main Streamlit app + scraping + Gemini logic
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── .streamlit/
    └── config.toml        # Streamlit theme and server config
```

## Notes

- **Google Maps**: Scraping is done with Playwright in headless mode. If the layout changes, selectors in `app.py` may need updating.
- **Gemini**: `GOOGLE_API_KEY` must be set; the app calls Gemini for owner detection from review text.
- **Rate / ToS**: Use responsibly; consider Google's terms of service and rate limits when scraping.

## License

Use at your own risk. For educational and internal lead generation only.
