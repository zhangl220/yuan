"""Optional public recipe search; never adds ingredients or nutrition to a photo."""
import base64
import re
import time
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import requests


def _external_url(value):
    try:
        parsed = urlsplit(value)
        if parsed.hostname and parsed.hostname.endswith('bing.com') and parsed.path.startswith('/ck/'):
            encoded = parse_qs(parsed.query).get('u', [''])[0]
            if encoded.startswith('a1'):
                value = base64.urlsafe_b64decode(encoded[2:] + '=' * (-len(encoded[2:]) % 4)).decode('utf-8')
                parsed = urlsplit(value)
        if parsed.scheme in ('https', 'http') and parsed.hostname and not parsed.username and \
                not parsed.hostname.endswith('bing.com') and parsed.hostname not in ('localhost', '127.0.0.1'):
            return value[:1500]
    except (ValueError, UnicodeError):
        pass
    return None


class RecipeSearchParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self.active = False
        self.heading = False
        self.paragraph = False
        self.row = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'li' and 'b_algo' in attrs.get('class', '').split():
            self.active = True
            self.row = {'title': '', 'url': '', 'snippet': ''}
        if not self.active:
            return
        if tag == 'h2':
            self.heading = True
        elif tag == 'a' and self.heading:
            self.row['url'] = _external_url(attrs.get('href', '')) or ''
        elif tag == 'p':
            self.paragraph = True

    def handle_data(self, data):
        if self.active and self.heading:
            self.row['title'] += data
        elif self.active and self.paragraph:
            self.row['snippet'] += data

    def handle_endtag(self, tag):
        if tag == 'h2':
            self.heading = False
        elif tag == 'p':
            self.paragraph = False
        elif tag == 'li' and self.active:
            if self.row['url'] and self.row['title'].strip():
                self.results.append({key: value.strip()[:500] if key != 'url' else value
                                     for key, value in self.row.items()})
            self.active = False
            self.heading = self.paragraph = False


class RecipeSiteParser(HTMLParser):
    """Read names and ingredient text from public Xiachufang search results."""
    def __init__(self):
        super().__init__()
        self.results, self.row = [], None
        self.field = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get('class', '').split()
        if tag == 'p' and 'name' in classes:
            if self.row and self.row['url'] and self.row['title']:
                self.results.append(self.row)
            self.row = {'title': '', 'url': '', 'snippet': ''}
            self.field = 'title'
        elif tag == 'p' and 'ing' in classes and self.row is not None:
            self.field = 'snippet'
        elif tag == 'a' and self.field == 'title' and self.row is not None:
            href = attrs.get('href', '')
            if re.fullmatch(r'/recipe/\d+/?', href):
                self.row['url'] = 'https://www.xiachufang.com' + href

    def handle_data(self, data):
        if self.row is not None and self.field:
            self.row[self.field] += data

    def handle_endtag(self, tag):
        if tag == 'p':
            self.field = None

    def finish(self):
        if self.row and self.row['url'] and self.row['title']:
            self.results.append(self.row)
        return [{key: re.sub(r'\s+', ' ', value).strip()[:500] for key, value in row.items()}
                for row in self.results]


def lookup_recipe_references(dish_name, timeout=4):
    """Only dish names leave the server; the search never receives the photo."""
    if not dish_name or not isinstance(dish_name, str):
        return []
    deadline = time.monotonic() + timeout
    # Generic descriptions such as "辣味杂蔬炒鸡丁" are not established recipe
    # titles. Search the recognisable main food plus cooking method instead.
    keyword = next((word for word in ('鸡丁', '牛肉', '猪肉', '鸡肉', '豆腐', '虾仁', '鱼片', '鸡蛋', '炒饭') if word in dish_name), dish_name[:40])
    try:
        response = requests.get('https://www.xiachufang.com/search/', params={'keyword': keyword + ' 炒菜'},
                                headers={'User-Agent': 'Mozilla/5.0', 'Accept-Language': 'zh-CN'},
                                timeout=(min(1.5, timeout/3), max(.5, timeout * .6)))
        response.raise_for_status()
        parser = RecipeSiteParser()
        parser.feed(response.text[:600_000])
        rows = parser.finish()
        if rows:
            terms = [word for word in ('鸡', '肉', '土豆', '菠萝', '椒', '芹菜', '蒜苔', '豆角', '杂蔬') if word in dish_name]
            rows.sort(key=lambda row: sum(term in row['title'] or term in row['snippet'] for term in terms), reverse=True)
            return list({row['url']: row for row in rows}.values())[:3]
    except (requests.RequestException, ValueError):
        pass
    remaining = deadline - time.monotonic()
    if remaining < 1:
        return []
    try:
        response = requests.get('https://cn.bing.com/search', params={'q': dish_name[:60] + ' 做法 食材'},
                                headers={'User-Agent': 'Mozilla/5.0', 'Accept-Language': 'zh-CN'},
                                timeout=(min(1, remaining/3), max(.5, remaining * .6)))
        response.raise_for_status()
        parser = RecipeSearchParser()
        parser.feed(response.text[:600_000])
        return list({row['url']: row for row in parser.results}.values())[:3]
    except (requests.RequestException, ValueError):
        return []
