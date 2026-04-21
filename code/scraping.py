"""
scraping.py — Web Scraping avec BeautifulSoup et Selenium
Module Python pour Data Science 2
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
import time
import random
import os

# -------------------------------------------------------
# Section 1 : BeautifulSoup — Pages Statiques
# -------------------------------------------------------

def scrape_quotes(base_url="https://quotes.toscrape.com", max_pages=5):
    """
    Scrape les citations depuis quotes.toscrape.com (site d'entraînement).

    Args:
        base_url  : URL de base
        max_pages : Nombre maximum de pages

    Returns:
        pd.DataFrame: colonnes [citation, auteur, tags, page]
    """
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Educational Scraper)"})

    all_quotes = []

    for page in range(1, max_pages + 1):
        url = f"{base_url}/page/{page}/"
        print(f"  [BS4] Scraping page {page}/{max_pages} : {url}")

        response = session.get(url, timeout=10)
        if response.status_code != 200:
            print(f"  Arrêt : status {response.status_code}")
            break

        soup = BeautifulSoup(response.content, "html.parser")
        divs = soup.find_all("div", class_="quote")

        if not divs:
            print("  Plus de contenu, arrêt.")
            break

        for d in divs:
            all_quotes.append({
                "citation": d.find("span", class_="text").text.strip(),
                "auteur":   d.find("small", class_="author").text.strip(),
                "tags":     ", ".join(t.text for t in d.find_all("a", class_="tag")),
                "page":     page
            })

        time.sleep(random.uniform(0.5, 1.5))  # Pause polie

    df = pd.DataFrame(all_quotes)
    print(f"\n✅ {len(df)} citations extraites.")
    return df


def scrape_financial_news(url="https://www.cnbc.com/finance/"):
    """
    Scrape les titres de news financières depuis CNBC.

    Returns:
        pd.DataFrame | None
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    print(f"[BS4] Fetching news from {url}...")
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Erreur de requête : {e}")
        return None

    soup = BeautifulSoup(response.content, "html.parser")
    news_items = []

    # Sélection des cards (structure CNBC — peut évoluer)
    cards = soup.find_all("div", class_="Card-textContent")

    for card in cards:
        title_tag = card.find("a", class_="Card-title")
        time_tag  = card.find("time")

        if title_tag:
            link = title_tag.get("href", "")
            news_items.append({
                "headline":  title_tag.text.strip(),
                "timestamp": time_tag.text.strip() if time_tag
                             else datetime.now().strftime("%Y-%m-%d"),
                "link":      link if link.startswith("http")
                             else f"https://www.cnbc.com{link}"
            })

    if not news_items:
        print("  Aucun article trouvé (structure HTML peut avoir changé).")
        return None

    df = pd.DataFrame(news_items)
    print(f"✅ {len(df)} articles extraits.")
    return df


# -------------------------------------------------------
# Section 2 : Selenium — Pages Dynamiques
# -------------------------------------------------------

def create_selenium_driver(headless=True):
    """
    Crée un WebDriver Chrome configuré.

    Args:
        headless: Mode invisible si True

    Returns:
        webdriver.Chrome
    """
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.service import Service
        from webdriver_manager.chrome import ChromeDriverManager

        options = webdriver.ChromeOptions()
        if headless:
            options.add_argument("--headless")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--window-size=1920,1080")
        options.add_argument(
            "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
        )
        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=options
        )
        return driver
    except ImportError:
        print("Selenium non installé : pip install selenium webdriver-manager")
        return None


def scrape_dynamic_quotes(max_pages=3):
    """
    Scrape quotes.toscrape.com/js/ (version JavaScript, nécessite Selenium).

    Returns:
        pd.DataFrame
    """
    try:
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
    except ImportError:
        print("Selenium non disponible.")
        return pd.DataFrame()

    driver = create_selenium_driver(headless=True)
    if driver is None:
        return pd.DataFrame()

    all_data = []

    try:
        for page in range(1, max_pages + 1):
            url = f"http://quotes.toscrape.com/js/page/{page}/"
            print(f"  [Selenium] Page {page} : {url}")
            driver.get(url)

            wait = WebDriverWait(driver, 10)
            wait.until(
                EC.presence_of_element_located((By.CLASS_NAME, "quote"))
            )

            quotes = driver.find_elements(By.CLASS_NAME, "quote")
            if not quotes:
                break

            for q in quotes:
                all_data.append({
                    "citation": q.find_element(By.CLASS_NAME, "text").text,
                    "auteur":   q.find_element(By.CLASS_NAME, "author").text,
                    "source":   "selenium_js"
                })

            time.sleep(1)

    finally:
        driver.quit()

    df = pd.DataFrame(all_data)
    print(f"✅ {len(df)} citations Selenium extraites.")
    return df


# -------------------------------------------------------
# Main
# -------------------------------------------------------

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("=" * 55)
    print("  SCRAPING DEMO — Module Python DS2")
    print("=" * 55)

    # --- 1. BeautifulSoup ---
    print("\n[1/3] BeautifulSoup — Quotes statiques")
    df_bs4 = scrape_quotes(max_pages=3)
    if not df_bs4.empty:
        out = "data/quotes_bs4.csv"
        df_bs4.to_csv(out, index=False, encoding="utf-8")
        print(f"   Sauvegardé : {out}")
        print(df_bs4.head(3).to_string())

    # --- 2. Selenium ---
    print("\n[2/3] Selenium — Quotes dynamiques")
    df_sel = scrape_dynamic_quotes(max_pages=2)
    if not df_sel.empty:
        out = "data/quotes_selenium.csv"
        df_sel.to_csv(out, index=False, encoding="utf-8")
        print(f"   Sauvegardé : {out}")

    # --- 3. News financières ---
    print("\n[3/3] News CNBC (peut nécessiter une connexion réseau)")
    df_news = scrape_financial_news()
    if df_news is not None and not df_news.empty:
        out = "data/financial_news.csv"
        df_news.to_csv(out, index=False, encoding="utf-8")
        print(f"   Sauvegardé : {out}")

    print("\n✅ Scraping terminé.")
