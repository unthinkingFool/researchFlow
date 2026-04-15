from langchain_core.tools import tool
import os
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from dotenv import load_dotenv
from rich import print
load_dotenv()

tavily=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for the given query and return the most recent and reliable  results.Return titles, URLs,snippets."""
    results= tavily.search(query, max_results=5)

    out=[]

    for r in results["results"]:
        out.append(f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n")

    return "\n-------\n".join(out)


@tool
def web_scrape(url: str) -> str:
    """Scrape the content of the given URL and return the clean text for deeper reading."""
    try:
        response = requests.get(url , headers={"User-Agent": "Mozilla/5.0"},timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        for script in soup(["script", "style","nav","footer"]):
            script.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]  # Return first 3000 characters
    except Exception as e:
        return f"Error scraping {url}: {str(e)}"
    

