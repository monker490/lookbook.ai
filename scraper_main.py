import asyncio
from os import getenv
from rnet import Impersonate, Client, Proxy, Response
from selectolax.parser import HTMLParser
import json

from rich import print
from asynciolimiter import Limiter

def create_client() -> Client:
    proxyUS = getenv("proxy")
    if proxyUS is None:
        raise Exception("Proxy is not set")
    proxies = [
        Proxy.http(proxyUS),
        Proxy.https(proxyUS),
    ]

    return Client(impersonate=Impersonate.Firefox136, proxies=proxies)


async def fetch_urls(client: Client, urls: list, limiter: Limiter) -> list[Response]:
    tasks = [limiter.wrap(client.get(url)) for url in urls]
    return await asyncio.gather(*tasks)

def parse_resp(response: str) -> list| None:
    urls = []
    html = HTMLParser(response)
    json_data = html.css("script[type='application/ld+json']")
    for ld in json_data:
        if "ItemList" in ld.text():
            store_products = json.loads(ld.text())
            if store_products is not None:
                for product in store_products["itemListElement"]:
                    urls.append(product["url"])
                return urls
        if "Product" in ld.text():
            return json.loads(ld.text())

    return None
    

async def main() -> None:
    rate_limiter = Limiter(200 / 20)
    shop_urls = [
        "https://www.etsy.com/uk/shop/JourneymanHandcraft",
        "https://www.etsy.com/uk/shop/MenaIllustration"
    ]
    results = []
    client = create_client()
    responses = await fetch_urls(client, shop_urls, rate_limiter)
    for resp in responses:
        print(resp.status_code)
        product_urls = parse_resp(await resp.text)
        if product_urls is not None:
            print("urls found: ", product_urls)
            response = await fetch_urls(client, product_urls, rate_limiter)
            for resp in responses:
                print(resp.status_code)
                product_data = parse_resp(await resp.text())
                results.append(product_data)
    
    print("total results:", len(results))
    with open("results.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    asyncio.run(main())
