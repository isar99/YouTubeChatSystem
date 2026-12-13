from urllib.parse import urlparse, parse_qs
import re

# Youtube video ID extraction
def extract_video_id(url: str):
    parsed_url = urlparse(url)
    print(parsed_url)
    if parsed_url.hostname in ('youtu.be', 'www.youtu.be'):
        return parsed_url.path.lstrip('/')

    if parsed_url.hostname in ('youtube.com', 'www.youtube.com',
                               'm.youtube.com'):
        if parsed_url.path == '/watch':
            query_params = parse_qs(parsed_url.query)
            return query_params.get('v', [None])[0]

        match = re.match(r'^/(?:embed|v)/([^/?]+)', parsed_url.path)
        if match:
            return match.group(1)
    return None
