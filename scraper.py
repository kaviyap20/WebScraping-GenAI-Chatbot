
import requests
from bs4 import BeautifulSoup


def scrape_website(url):

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; LearningBot/1.0)"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unwanted elements
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        # Extract website text
        text = soup.get_text(separator=" ", strip=True)

        if not text:
            return False, "No text found on website."

        # Save website data
        with open("data.txt", "w", encoding="utf-8") as file:
            file.write(text)

        print("Website data extracted successfully!")
        print("Total characters:", len(text))

        return True, text

    except requests.RequestException as e:
        return False, str(e)


# Test
if __name__ == "__main__":

    url = input("Enter Website URL: ")

    success, result = scrape_website(url)

    if success:
        print("Scraping completed!")
    else:
        print("Error:", result)
