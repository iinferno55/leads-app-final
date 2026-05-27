# Solo Owner Leads — Project Context

## What This Is
A Streamlit app for cold-call lead generation. It scrapes Google Maps for local service businesses, uses AI to classify which ones are solo-owner operated (i.e. worth calling), and stores them in a local SQLite database with call-tracking status. The owner runs it locally and calls the leads directly from the UI.

## How to Run
```
py -m streamlit run app.py
```
Always use `py`, not `python` or `python3`.

---

## File Map

| File | Purpose |
|---|---|
| `app.py` | Entire application (~7100 lines). Scraper, AI pipeline, and Streamlit UI all in one file. |
| `leads_db.py` | SQLite persistence. Schema, upsert logic, call-tracking updates. |
| `dataforseo_client.py` | DataForSEO API wrapper. `maps_search()`, `fetch_reviews_batch()`. |
| `saas_theme.css` | All CSS. RenoLens-inspired light blue theme. |
| `.streamlit/config.toml` | Streamlit theme config. `base=light`, `primaryColor=#2563EB`. |
| `.env` | `DATAFORSEO_LOGIN`, `DATAFORSEO_PASSWORD`, `GOOGLE_API_KEY`. |
| `leads.db` | SQLite database. WAL mode. |
| `review_training_labels.csv` | Human-labeled training data (kept; the trained model is used by owner evaluation). |
| `review_trainer_model.json` | Saved few-shot model weights, consumed by owner evaluation. |
| `processed_places_cache.json` | Playwright scrape cache (avoids re-scraping known places). |
| `requirements.txt` | `streamlit`, `playwright`, `pandas`, `python-dotenv`, `requests`, `streamlit-extras`. |

---

## Key Constants (top of app.py ~line 56)

```python
NICHES = ["plumber", "HVAC", "electrician", ...]  # reference list only (UI uses free-text input now)
MIN_CONFIDENCE = 0.7                  # threshold to be a "qualified lead"
MIN_REVIEWS = 2 / MAX_REVIEWS = 120  # review count window for candidate filtering
OWNER_WORKERS = 8                     # parallel threads for owner detection
EARLY_STOP_REVIEW_SNIPPETS = 8       # reviews needed before running Gemini
LISTING_WORKERS = 4                  # parallel Playwright listing workers
CACHE_SCHEMA_VERSION = 4             # bump to invalidate processed_places_cache.json
```

---

## Architecture: Two Scrape Paths

### Path 1 — Playwright (free, default)
`scrape_google_maps(city, niche, max_pages, ...)` — **app.py ~line 2082**
- Opens headless Chromium, searches Google Maps, scrolls the results panel.
- Clicks each listing to pull reviews, runs Gemini owner detection inline.
- `max_pages` → `scroll_rounds = max(12, max_pages * 3)`. Max pages slider is 1–10.
- Early-stop: returns as soon as `target_leads` qualified leads found (pass `None` to disable).
- `max_businesses` slices the candidate list before processing. Pass `None` for no cap.
- Results cached in `processed_places_cache.json`.

### Path 2 — DataForSEO (paid API)
`scrape_dataforseo(*, city, niche, max_businesses, maps_depth, ...)` — **app.py ~line 5250**
- Calls `maps_search()` (Google Maps SERP), then `fetch_reviews_batch()` in parallel.
- `maps_depth` controls how many results Maps API returns (default 100, max 700).
- When `max_businesses=None`, processes ALL filtered places (no cap).
- Filters businesses by: `MIN_REVIEWS ≤ review_count ≤ MAX_REVIEWS` and closing hours 5–6pm.
- Requires `DATAFORSEO_LOGIN` and `DATAFORSEO_PASSWORD` in `.env`.

### Owner Detection
`detect_owner(reviews_text, business_name)` — **app.py ~line ~800**
- Sends review text to Google Gemini with a few-shot prompt.
- Returns `{owner_name, solo: bool, confidence: float, reason: str}`.
- Falls back to reply-signature name extraction if Gemini finds nothing.
- Qualified lead = `solo=True AND confidence >= 0.7 AND owner_name not empty/unknown`.

---

## UI Structure

### Pages
- **Lead Finder** — main scraping + results UI (only page; Review Trainer was removed)

### Lead Finder Sidebar (app.py ~line 6562)
- Branding (Solo Leads logo)
- **SEARCH**: City (text input), Business type/Niche (text input, default "plumber")
- **Target qualified leads** slider (1–50), **Max result pages** slider (1–10)
- **DATA SOURCE**: DataForSEO checkbox + location/depth/priority settings when enabled
- **Advanced** expander: Show browser window, Debug mode + max businesses slider
- **Start Scraping** button (primary, blue)
- **Scrape entire city** button (secondary, blue outline) — removes all caps: `max_pages=30`, `max_businesses=None`, `target_leads=None`, `maps_depth=700`
- **DATABASE** stats section + **View All Saved Leads** button

### Cap Logic When Buttons Are Clicked (app.py ~line 6839)
```python
if entire_city:
    effective_max = None, max_pages_used = 30, target_leads_used = None, maps_depth_used = 700
elif debug_mode:
    effective_max = debug_max_businesses, ...normal slider values...
else:
    effective_max = min(target_leads * 6, 60)  # heuristic
```

### Results Display
- KPI strip (total scraped, qualified, new to DB, updated)
- Qualified leads table (editable: status, notes columns)
- Download buttons: all results CSV, solo owners CSV
- "View All Saved Leads" → full history table with status editing

---

## Database Schema (leads_db.py)

```sql
leads (
  id, place_id, phone_digits,         -- dedup keys
  business_name, address, phone, website, rating,
  owner_name, confidence_score, num_reviews, solo,
  source, search_city, search_niche, scraped_at,
  status,      -- call tracking: New / Called / No Answer / Answered / Interested / Not Interested
  notes,       -- free text
  last_called  -- ISO timestamp, auto-set on status change
)
```

**Dedup priority:** place_id → phone_digits → name+address match.
**Upsert behavior:** scrape fields update, call tracking (status/notes/last_called) is NEVER overwritten.

### DB Functions
- `init_db(path)` → connection
- `upsert_leads(conn, rows, city, niche)` → `(new_count, updated_count)` — also mutates each row dict with `_db_id`, `_db_status`, `_db_notes`, `_db_last_called`
- `update_lead_tracking(conn, lead_id, status, notes)`
- `get_all_leads(conn)` → all leads, newest first
- `get_lead_stats(conn)` → `{total, qualified, called, interested}`

---

## Theme

**Palette (RenoLens-inspired):**
- Background: `#D6E0F5` (medium blue-tinted)
- Sidebar/cards: `#FFFFFF`
- Primary blue: `#2563EB`
- Accent cyan: `#38BDF8` (used in progress bar gradient)
- Dark text: `#111827`
- Secondary text: `#6B7280`
- Borders: `#E2E8F0`

**config.toml:** `base=light`, `primaryColor=#2563EB`, `backgroundColor=#D6E0F5`, `secondaryBackgroundColor=#FFFFFF`, `textColor=#111827`

**CSS file:** `saas_theme.css` — loaded via `_inject_saas_theme()` (app.py ~line 6512) which reads the file and injects `<style>` into the page.

**Secondary buttons** are styled as blue outline (border: 1.5px solid #2563EB, white bg, blue text).
**Primary button text** needs explicit `color: #FFFFFF !important` on `p/span/div` children because Streamlit's light base theme injects dark text via a `<p>` wrapper.
**Progress bar:** `#FFFFFF` track, `linear-gradient(90deg, #2563EB, #38BDF8)` fill.

---

## Review Trainer (removed)
The Review Trainer UI page has been removed. The trained model file
(`review_trainer_model.json`) and labels CSV are still on disk and are
consumed by `score_would_call_probability()` during owner evaluation.

---

## Environment Variables (.env)
```
DATAFORSEO_LOGIN=your@email.com
DATAFORSEO_PASSWORD=yourpassword
GOOGLE_API_KEY=...           # required for owner detection (Gemini)
```

---

## Important Patterns & Gotchas

- **Windows + Playwright**: Must use `asyncio.WindowsProactorEventLoopPolicy()` and run scraper on the main thread. Streamlit reruns break subprocess asyncio otherwise.
- **Streamlit reruns**: All scraping happens in the main `if start_clicked or scrape_all_clicked:` block (app.py ~line 6806). Never move this to a thread.
- **Cache invalidation**: Bump `CACHE_SCHEMA_VERSION` to force re-scrape of all cached places.
- **`NICHES` list**: Still exists in code (used as noise-word filter reference) but the UI uses free-text inputs, not the dropdown.
- **DataForSEO `max_businesses=None`**: The old fallback was `50`. Now correctly processes all filtered places when `None` is passed.
- **Worktrees**: **NEVER use git worktrees.** Always work directly in the main branch at `C:\Users\iInferno\maps-leads-app`. Do not create or switch to any worktree directory.
- **Logging**: Rotates in `logs/app.log`. Use `log_event(component, level, message, **kwargs)` for structured logs.
