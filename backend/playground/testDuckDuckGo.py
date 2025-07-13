import json
from duckduckgo_search import DDGS

def search_duckduckgo(keywords):
    search_term = " ".join(keywords)
    with DDGS() as ddgs:
        return list(ddgs.text(keywords=search_term, region="cn-zh", safesearch="on", max_results=5))

if __name__ == "__main__":
    keywords = ["若塔", "最新消息"]
    print(json.dumps(search_duckduckgo(keywords), ensure_ascii=False))